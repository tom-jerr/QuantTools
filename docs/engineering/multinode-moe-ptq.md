# 多机 MoE 权重读取到 PTQ 导出

本文按当前 `src/quantools/` 实现说明一次多机 PTQ：模型权重如何定位到 safetensors 分片、MoE 专家权重如何分发、各 rank 如何校准和量化，以及输出如何回收到 rank 0 并验证。它是代码路径说明；与[总体架构设计](../architecture.md)有差异时，以本文标出的当前行为和代码为准。

默认路径是 `storage: rank0_scatter_gather`、`forward_mode: layer_stream`。`quantize` 需要一份 recipe；recipe 可以手工准备，也可以先运行可选的 `diagnose` 生成。PTQ 中的 checkpoint 结构校验不代表下游任务精度已通过，外部模型评测是后续的独立步骤。

## 1. 架构与数据所有权

下图展示默认的分层流式 MoE 路径。共享 POSIX 存储的直接读取路径用虚线表示。图中的结果汇集指 CLI 的逐单元导出流程：rank 0 保留本地 tensors，其他 rank 发送各自的全部本地 tensor payload（包括重复 key），rank 0 收到后对重复 key 保留自己的副本；它不是 `StorageTransport.gather_unit_shards` 这个通用保存接口。

```mermaid
flowchart LR
    Source["源 checkpoint<br/>config.json · model.safetensors.index.json · safetensors 分片"]
    Calib["calib_data"]
    Topology["每个 rank 解析拓扑<br/>LayerUnit / TensorRef"]

    subgraph Rank0["Rank 0"]
        Loader0["LazyShardLoader<br/>按 unit 懒读和解码"]
        Engine0["LayerStreamingEngine<br/>前向 + 本地专家计算"]
        Backend0["量化 backend<br/>格式化本地结果"]
        Gather0["逐单元结果收集"]
        Exporter["ShardExporter<br/>写 unit shards 并 finalize"]
        Validator["validate_checkpoint"]
    end

    subgraph Workers["Rank 1 … N-1"]
        LoaderN["shared_posix 时的 LazyShardLoader"]
        EngineN["LayerStreamingEngine<br/>前向 + 分配到本 rank 的专家"]
        BackendN["量化 backend<br/>格式化本地结果"]
    end

    Transport["StorageTransport<br/>rank0_scatter_gather / shared_posix"]
    MoEReduce["torch.distributed all_reduce(SUM)<br/>合并 routed expert 输出"]

    Source -->|"config / index / shard header"| Topology
    Topology --> Engine0
    Topology --> EngineN
    Calib -->|"每个 rank 加载同一份 token batch"| Engine0
    Calib -->|"当前 quantize 流程不切分样本"| EngineN

    Source -->|"rank0_scatter_gather：rank 0 读本轮 unit payload"| Loader0
    Loader0 --> Transport
    Engine0 -->|"rank0_scatter_gather：汇集 expert ID"| Transport
    EngineN -->|"rank0_scatter_gather：汇集 expert ID"| Transport
    Transport -->|"rank0_scatter_gather：dense 本地可用并广播"| Engine0
    Transport -->|"rank0_scatter_gather：dense 广播"| EngineN
    Transport -->|"rank0_scatter_gather：按 expert ID 点对点发送"| EngineN
    Loader0 -->|"rank 0 本地权重"| Engine0
    Source -.->|"shared_posix：本地懒读"| Loader0
    Source -.->|"shared_posix：各 rank 本地懒读"| LoaderN
    LoaderN -.-> EngineN

    Engine0 -->|"本地 routed 输出"| MoEReduce
    EngineN -->|"本地 routed 输出"| MoEReduce
    MoEReduce -->|"归并后的 routed 输出进入后续前向"| Engine0
    MoEReduce -->|"归并后的 routed 输出进入后续前向"| EngineN
    Engine0 --> Backend0
    EngineN --> BackendN
    Backend0 --> Gather0
    BackendN -->|"元数据 + 本 rank 全部 tensor payload（含重复 key）"| Gather0
    Gather0 --> Exporter --> Validator
```

图中省略了 `pp` 的阶段间激活传递。PP 会把连续的 units 分给不同 rank；其具体差异见[执行模式](#5-执行模式与误差传播)。

## 2. 从索引定位 MoE 专家权重

### 2.1 拓扑解析只建立引用

`parse_topology` 读取 `config.json` 和 safetensors key 到文件名的映射，不会把模型 tensor payload 全部载入内存。映射优先来自 `model.safetensors.index.json`；否则读取单文件 safetensors 的 key，或扫描分片文件头建立映射。

拓扑适配器把参数分成有序的 `LayerUnit`：embedding、decoder layer、final norm 和 lm head。decoder unit 的普通参数记录在 `tensor_refs`；匹配 `*.experts.{expert_id}.*` 的 routed expert 参数则记录在 `moe_experts[expert_id]`。例如：

```text
model.layers.12.mlp.experts.17.gate_proj.weight
    → unit: model.layers.12
    → expert_id: 17
    → TensorRef: key + shard_file + source_format + 可选 scale/shape 引用
```

router 的 `mlp.gate`、attention、shared expert 和其他非 routed expert 参数仍属于该 unit 的普通 `tensor_refs`，因此会随 dense 部分提供给每个 rank。量化 scale 等辅助 key 不单独成为主参数；`TensorRef` 会指向它们，供 loader 配对读取。源为 packed FP4、带 scale 的 FP4 或 Block-FP8 时，来源格式由 key 和配置元数据确定。

MTP 参数不参与普通 decoder units。`passthrough_mtp: copy` 会保留其引用，最终由 rank 0 原样复制；`drop` 则不复制。

### 2.2 LazyShardLoader 按 unit 和专家读取

`LazyShardLoader.load_unit_tensors(unit, expert_ids, decode=True)` 组合普通参数引用与指定专家的引用，只打开相关 safetensors 分片并读取需要的 key。`decode=True` 时，解码器把源 FP8/FP4 等表示还原成计算所需的浮点权重；默认目标 dtype 为 BF16。`.weight_packed` 会按 loader 规则解码成模型计算使用的 `.weight` key。

需要原样保留源量化张量时，调用方可用 `decode=False` 取得原始权重和相关 scale/shape key；`preserve_source` 路径会用它保留忽略模块的源表示。普通 PTQ 前向使用解码后的权重。

## 3. 多机启动与权重传输

`init_dist_context` 从 torchrun 环境变量读取 rank、world size 和 local rank，并初始化 `torch.distributed`；有 CUDA 时默认选择 NCCL，否则使用 Gloo。各 rank 必须使用兼容的 recipe、拓扑与 unit 选择，并遵守相同的 collective 和点对点消息协议。

### `rank0_scatter_gather`

这是 recipe 的默认 storage 模式。`_build_engine` 只在 rank 0 创建 `LazyShardLoader`，但**每个 rank 都会解析拓扑并读取模型配置与索引元数据**。如果没有 index 文件、需要扫描 safetensors 文件头，其他 rank 也要能访问相应文件头。因此它不等于“只有 rank 0 需要看到模型目录”：至少配置和索引（或供拓扑扫描的文件头）要对所有 rank 可见；tensor payload 由 rank 0 读取。recipe、校准数据也由各 rank 加载，必须在各 rank 可访问。

在普通 `layer_stream` MoE unit 上，所有 rank 先汇集各自的 expert ID 分配。rank 0 加载 dense 部分和分配给各 rank 的专家权重，然后：

- dense tensors（包括 router 与 shared expert 权重）广播给所有 rank；
- routed expert tensors 按 expert 分配发送到对应 rank；未参与专家分片的调用会退化为每个 rank 请求全部专家。

`partition_experts` 在没有 `expert_token_counts` 时按 expert ID 对 `world_size` 取模；带 token 计数时可使用 LPT 贪心负载均衡。当前 `_run_quantize_pipeline` 调用流式引擎时没有传 `expert_token_counts`，所以 PTQ 主路径使用取模分配。rank 0 会承担该层源权重读取和发送的工作。

**文件可见性：**标准 layer-stream PTQ 的输出由 rank 0 写入；其他 rank 不必写同一个输出目录。每个 rank 仍须能读 recipe、`config.json`、拓扑所需的索引/文件头以及校准数据。

### `shared_posix`

每个 rank 都创建 loader，从共享 POSIX 路径直接读取本 rank 负责的层/专家权重；读取权重时不需要 rank 0 再发送 payload。对应地，各 rank 都必须能读源 safetensors。标准 layer-stream PTQ 仍通过 CLI 的逐单元 gather 汇总到 rank 0 导出；PP + `shared_posix` 是例外，各 stage rank 会直接把自己的 unit shard 写入共享输出目录，rank 0 最后 finalize。

`StorageTransport.gather_unit_shards` 是 IO 模块提供的通用接口，shared-posix 模式下会按 rank 保存独立文件，rank0 模式下由 rank 0 合并；CLI PTQ 的导出则使用自己的 per-unit gather 和 `ShardExporter`，不要把这两个接口当成同一条实现路径。

## 4. PTQ 主流程

```mermaid
flowchart TD
    Entry{"配方来源？"}
    Diagnose["可选 diagnose 或 run --auto 前置诊断<br/>分析后保存 recipe.yaml"]
    Recipe["已有 recipe.yaml 或诊断生成的 recipe.yaml"]
    Start["进入 quantize 阶段<br/>每个 rank 使用 recipe 并运行 PTQ pipeline"]
    Topo["解析 config / safetensors key map<br/>构造 ModelTopology 与 LayerUnit"]
    Check["校验 recipe 与源格式、拓扑、旋转约束"]
    Calib["每个 rank 加载 calib_data<br/>当前量化路径不显式切分 token batch"]
    Unit["选取下一个 LayerUnit"]
    Storage{"storage 模式？"}
    ReadRank0["rank 0 懒读源 tensors"]
    DecodeRank0["rank 0 按 TensorRef 解码<br/>按需保留 raw tensors"]
    Scatter["广播已解码 dense 权重<br/>MoE 时发送已解码 expert slices"]
    ReadShared["各 rank 从 shared_posix 懒读本地权重"]
    DecodeShared["各 rank 本地按 TensorRef 解码<br/>按需保留 raw tensors"]
    Forward["本层量化仿真前向<br/>MoE 路由 top-k，本地专家计算"]
    MoE{"本层有 routed experts？"}
    Reduce["all_reduce routed expert 输出<br/>构成一致的后续层输入"]
    Quant["应用 recipe 的变换 / KV 校准<br/>backend 量化权重"]
    Pack["format_unit_tensors<br/>收集 per-unit tensor 与 metadata"]
    More{"还有待处理的 unit？"}
    MTP{"passthrough_mtp？"}
    CopyMTP["rank 0 复制 MTP raw tensors"]
    Finalize["rank 0 finalize<br/>写 index、config、manifest"]
    Validate["rank 0 validate_checkpoint<br/>并向各 rank 返回报告"]
    Eval{"是否运行外部质量评测？"}
    External["下游引擎评测或 --eval-cmd<br/>产生 eval_results.json"]
    Feedback{"反馈门限是否触发自动补丁？"}
    HotSwap["feedback 生成下一轮 recipe<br/>可只重跑选中 layers"]
    Ready(["通过结构校验的 PTQ checkpoint"])

    Entry -->|"手工配方 / 已有配方"| Recipe
    Entry -->|"先诊断"| Diagnose --> Recipe
    Recipe --> Start --> Topo --> Check --> Calib --> Unit --> Storage
    Storage -->|"rank0_scatter_gather"| ReadRank0 --> DecodeRank0 --> Scatter
    Storage -->|"shared_posix"| ReadShared --> DecodeShared
    Scatter --> Forward --> MoE
    DecodeShared --> Forward
    MoE -->|"是"| Reduce --> Quant
    MoE -->|"否"| Quant
    Quant --> Pack --> More
    More -->|"是"| Unit
    More -->|"否"| MTP
    MTP -->|"copy"| CopyMTP --> Finalize
    MTP -->|"drop / 无 MTP"| Finalize
    Finalize --> Validate --> Eval
    Eval -->|"否"| Ready
    Eval -->|"是"| External --> Feedback
    Feedback -->|"否"| Ready
    Feedback -->|"是"| HotSwap --> Unit
```

上图展示 layer-stream：MoE unit 会根据专家分配走 rank 0 分发，普通 dense unit 只广播 dense tensors；`shared_posix` 下每个 rank 自己加载本地分配的张量。PP 的阶段间传输与导出差异见下一节。

### 逐 unit 的计算与量化

`_run_quantize_pipeline` 先构建 topology、loader、transport、activation cache、profiler 和 engine，检查 recipe 与源模型约束，然后每个 rank 调用 `load_calibration_tokens`。当前代码没有在这里把样本切分给 ranks：各 rank 各自加载 recipe 指定的校准数据并构造完整 token batch。可先单独运行 `diagnose` 产出 metrics 与 recipe；`run --auto` 会先诊断再进入量化流程。诊断阶段生成的 recipe 不代表量化阶段复用了已载入 token batch，量化会重新读取校准数据。

对每个 unit，engine 获取其权重并执行前向与量化 callback。MoE layer-stream 时，各 rank 用同一份 hidden states 和 dense router 权重确定 top-k 路由，只计算本地持有的 routed experts；shared expert 在各 rank 本地计算，routed expert 的局部输出通过 `all_reduce(SUM)` 合并。合并后的 routed 输出参与本层结果，并可作为后续层的输入。量化 callback 随后根据 recipe 应用可选旋转、KV cache 校准和权重 backend，生成 `QuantizedUnitResult`。

每个 rank 将本地量化结果格式化为 tensors 与 metadata。CLI 的逐 unit gather 中，rank 0 保留本地 tensors，其他 rank 发送各自的全部本地 tensor payload（包括重复 key；不是只发送本 rank 独有的 key）；rank 0 收集规格/metadata 和数据，重复 tensor key 保留 rank 0 已有的版本，其余 key 则并入该 unit。接着 `ShardExporter` 写 `shards/unit_<unit>.safetensors` 与 unit metadata。`StorageTransport.gather_unit_shards` 是独立的通用 API，不参与这段 CLI 导出。

`error_propagation: true`（recipe 默认值）让量化仿真前向的输出继续流向后续 unit；关闭时，缓存命中的 unit 可用其缓存激活作为输入。PTQ 主流程开启 `prefetch=True`，但在多 rank `rank0_scatter_gather` 的 layer-stream 模式下，engine 禁用后台 collective 预取，避免其与主线程通信交错；shared-posix 的直接读取路径可使用后台预取。profiler 按 `io_decode`、`comm`、`compute`、`export` 记录阶段耗时。

## 5. 执行模式与误差传播

| 模式 | unit 分工 | 激活如何流动 | 权重如何到 rank |
|---|---|---|---|
| `layer_stream`（默认） | 每个 rank 顺序经过相同 unit；MoE routed experts 按 expert 分 rank | 每 rank 保有当前 batch；MoE routed 输出 all-reduce | 由 storage mode 决定；rank0 模式广播 dense、按 expert 发送 |
| `pp` | `partition_layers` 将连续 units 分成 rank stage | 当前 batch 从一个 stage 发送给下一个 stage | shared-posix 各 stage 自读；rank0 模式由 rank 0 读取并发送 stage 权重 |

PP 通过 `_run_pp_distributed` 执行，不走 layer-stream 的 MoE expert 切分：各 stage 的 MoE unit 加载完整专家权重。rank 0 汇集 stage 输出和 metadata；`shared_posix` 则让 stage rank 直接写其 shard 后由 rank 0 finalize。选择 PP 不代表当前会执行 EP 与 PP 的组合。

层并行 `run_layer_parallel` 是另一个 API，用于基于缓存激活并行执行独立 unit 工作；它不是 `forward_mode="pp"` 的别名。敏感度诊断使用流式前向和缓存输入，并可把 Top-K 可疑 unit 分配给 layer-parallel replay。

## 6. 导出、结构校验和质量反馈

完整量化结束后，rank 0 按 topology 顺序收集 unit shard metadata，并由 `ShardExporter.finalize` 生成：

- `model.safetensors.index.json`：tensor key 到输出 shard 的映射；
- `config.json`：保留源配置并写入 compressed-tensors 量化配置；
- `quantools_manifest.json`：unit shard、配方相关元信息、忽略项、变换和 warning 等摘要。

若 `passthrough_mtp: copy`，rank 0 会把 topology 中记录的 MTP raw tensors 写入 passthrough shard；`drop` 会移除 passthrough 文件。`CheckpointValidator` 随后检查配置/index 是否存在且可解析、权重映射的 shard 和 tensor key 是否齐全、tensor 是否包含 NaN/Inf，以及 packed weight、scale、shape 等结构约束。验证报告会广播给各 rank。它检查 checkpoint 完整性，不会运行 GSM8K、MMLU 等下游任务，也不保证模型质量。

质量闭环是可选的：可以先用 `diagnose` 产生 metrics 和建议 recipe，再执行 `quantize`；导出后由推理引擎团队评测，或由 `run --eval-cmd` 调用外部评测并产出 `eval_results.json`。`feedback` 根据评测门限生成下一轮配方，支持 `--auto-patch` 对选中层做 partial hot-swap；改动 Stage-0 全局旋转等不兼容项时需要完整重跑。结构校验通过和外部质量门限通过是两个不同结果。

## 7. 多机运行示例

下面先展示可选的诊断配方生成，再运行 PTQ。两条命令都在每台机器上执行，设置各自的 `NODE_RANK`；`MASTER_ADDR` 指向 rank 0 节点。recipe、模型配置/索引和校准数据路径须符合所选 storage mode 的可见性要求。若已准备好 recipe，可跳过 `diagnose`。

```bash
# 可选：前向敏感度诊断并生成 /shared/quantools/run/recipe.yaml
torchrun \
  --nnodes=2 \
  --nproc_per_node=8 \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port=29500 \
  -m quantools.cli diagnose \
  --model /models/moe-checkpoint \
  --base-scheme w4a8_kv8_head \
  --out /shared/quantools/run

# 使用该 recipe 执行多机 PTQ、导出并自动结构校验
torchrun \
  --nnodes=2 \
  --nproc_per_node=8 \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port=29500 \
  -m quantools.cli quantize \
  --recipe /shared/quantools/run/recipe.yaml
```

其中 `recipe.yaml` 的核心字段包括 `model_path`、`output_dir`、`storage`、`forward_mode`、校准数据、默认量化方案和可选的 per-module overrides。`rank0_scatter_gather` 可让权重 payload 只由 rank 0 访问，但多机 torchrun 网络、共享 recipe/calibration 访问和拓扑元数据访问仍需由集群部署保证。

## 8. 常见定位入口

| 现象/阶段 | 代码入口 |
|---|---|
| 模型 key、expert ID、MTP 和量化格式映射 | [`topology/adapter.py`](../../src/quantools/topology/adapter.py) |
| safetensors 懒读、源权重解码、两种 StorageTransport | [`io/loader.py`](../../src/quantools/io/loader.py)、[`io/decoder.py`](../../src/quantools/io/decoder.py) |
| rank、expert 分配、layer-stream、PP、激活传输 | [`distributed/context.py`](../../src/quantools/distributed/context.py)、[`distributed/engine.py`](../../src/quantools/distributed/engine.py) |
| MoE 前向路由和 routed output all-reduce | [`diagnostics/sensitivity.py`](../../src/quantools/diagnostics/sensitivity.py) 中的 `_run_unit_forward` |
| PTQ 主流程、backend dispatch、rank0 gather、诊断/反馈命令 | [`cli.py`](../../src/quantools/cli.py) |
| backend 注册和各算法实现 | [`backends/registry.py`](../../src/quantools/backends/registry.py)、[`backends/`](../../src/quantools/backends/) |
| unit shard 输出、checkpoint finalize、结构校验 | [`export/exporter.py`](../../src/quantools/export/exporter.py)、[`export/validator.py`](../../src/quantools/export/validator.py) |

## 9. 当前实现边界

- 默认 MoE PTQ 的 expert 分配是 expert ID 取模；虽然 engine API 支持 token-count LPT，quantize 主流程当前不提供该计数。
- 每个 rank 在 quantize 路径加载完整的校准 token batch；总体设计里提到的按样本 DDP 切分不是这里的当前实现。
- rank0 storage 模式仍要求所有 rank 读取拓扑所需的配置和索引元数据；无 index 时，拓扑适配器会扫描 safetensors 文件头。
- MoE 量化用 routed expert 权重切分和 routed output all-reduce；PP 路径则按连续 layer stage 分工并加载完整专家，不是 EP+PP 叠加。
- `StorageTransport.gather_unit_shards` 是单独的通用接口；CLI PTQ 导出走 `_gather_formatted_unit_to_rank0`/PP 分支及 `ShardExporter`。
- profiler 提供各 unit 的 IO/decode、通信、compute、export 阶段记录；文档不假设这些数值自动等同于集群端到端吞吐或下游模型准确率。
