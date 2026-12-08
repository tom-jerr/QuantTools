# QuanTools 架构设计

本文档描述 `src/quantools/` 的整体架构、核心抽象、数据流与扩展边界。关于多机 MoE 权重分发与通信协议的逐行实现细节，另见 [多机 MoE 权重读取到 PTQ 导出](engineering/multinode-moe-ptq.md)。

## 1. 设计目标

1. **显存与存储解耦**：超大 Dense / MoE 模型不整模加载到 CPU/GPU 内存，而是以 `LayerUnit` 为粒度懒加载、计算、量化、落盘并释放。
2. **模型无关的统一拓扑**：屏蔽 Llama / Qwen2 / Qwen3（含 QK-Norm、NeoX RoPE）/ DeepSeek-V3 等命名和源量化格式（BF16/FP16/Block-FP8/FP4）差异。
3. **异构混合精度与可插拔后端**：同一模型内不同层、不同线性模块可通过 YAML `overrides` 自由组合位宽、量化策略、旋转变换与量化后端。
4. **可观测与可迭代**：在量化前定位敏感层（`diagnose`），在量化后通过外部评测触发局部热替换回退（`feedback` + partial hot-swap），无需每次全量重跑。

## 2. 分层模块架构

```mermaid
flowchart TB
    CLI["CLI 编排层<br/>src/quantools/cli.py<br/>diagnose / quantize / feedback / run / validate"]

    subgraph ConfigData["配方与数据层"]
        Schema["schema/<br/>Recipe · QuantScheme · KVCacheConfig · TransformConfig · LayerUnit"]
        Data["data/calibration.py<br/>多领域采样 · ChatTemplate · 序列打包 · Self-Calib"]
    end

    subgraph ModelIO["拓扑与懒加载 I/O 层"]
        Topo["topology/adapter.py<br/>config / index 解析 -> ModelTopology & LayerUnit"]
        IO["io/loader.py & decoder.py<br/>LazyShardLoader · FP8/FP4 解码 · StorageTransport"]
    end

    subgraph Exec["分布式执行与变换层"]
        Dist["distributed/<br/>DistContext · LayerStreamingEngine · ActivationCache"]
        Trans["transforms/<br/>QuaRot / Hadamard / SpinQuant (R1-R4) · KV Cache 校准"]
        Backends["backends/<br/>BackendRegistry · native_gptq · native_rtn · llm_compressor · auto_round"]
    end

    subgraph ObsExport["诊断、导出与遥测层"]
        Diag["diagnostics/<br/>Sensitivity Profiler · Adaptive Policy · Metrics · 4-Chart Visualizer"]
        Export["export/<br/>ShardExporter · Packer · CheckpointValidator"]
        Tel["telemetry/profiler.py<br/>io_decode / comm / compute / export 阶段耗时"]
    end

    CLI --> Schema
    CLI --> Data
    CLI --> Topo
    CLI --> Dist
    CLI --> Diag
    CLI --> Export
    Topo --> IO --> Dist
    Dist --> Trans --> Backends --> Export
    Dist --> Tel
    Diag --> Schema
```

## 3. 核心抽象与职责

### 3.1 Schema 与配方解析 (`src/quantools/schema/`)
- **`types.py`**：定义 `TensorRef`（key、分片路径、源格式、关联 scale/shape key）、`LayerUnit`（`embedding` / `decoder_layer` / `norm` / `lm_head` / `mtp`、`tensor_refs`、`moe_experts`）、`ModelTopology`、`ActivationBatch`、`QuantizedUnitResult`、`DistContext`。
- **`recipe.py`**：基于 Pydantic v2 定义 `Recipe`、`QuantScheme`、`KVCacheConfig`、`TransformConfig`、`OverrideRule`、`EvalGateConfig`。
  - `resolve_module_config()` 按 `defaults` -> 顺序匹配 `overrides`（支持 `fnmatch` glob pattern）解析每个模块的最终配置，实现增量覆盖。

### 3.2 拓扑适配与懒加载 I/O (`src/quantools/topology/`, `src/quantools/io/`)
- **`parse_topology`**：只读 `config.json` 与 `model.safetensors.index.json`（无 index 时扫描 safetensors header），零 payload 占用。自动识别 MoE routed experts（`*.experts.{id}.*`）与 MTP 参数，并在导出时支持 `passthrough_mtp: copy | drop`。
- **`LazyShardLoader`**：按 `(unit, expert_ids)` 打开最小分片集合。`decode=True` 时通过 `decoder.py` 将源 FP8/FP4 解码为目标计算精度（默认 BF16）；`decode=False` 时保留原始张量与 scale，供 `ignore_mode: preserve_source` 原样透传。
- **`StorageTransport`**：抽象 `rank0_scatter_gather`（rank 0 读盘后广播 dense 并点对点分发 routed experts）与 `shared_posix`（各 rank 本地懒读）。

### 3.3 分布式执行引擎 (`src/quantools/distributed/`)
- **`LayerStreamingEngine`**：
  - `forward_mode: layer_stream`（默认）：逐 unit 流式前向，支持 `error_propagation: true`（量化仿真输出作为下一层输入，贴合真实误差累积）或关闭以复用 `ActivationCache`。MoE 层各 rank 仅计算本地专家并通过 `all_reduce(SUM)` 归并。
  - `forward_mode: pp`：通过 `partition_layers` 将连续 unit 划分到各 rank stage，跨 stage 传递激活张量。
  - `run_layer_parallel`：面向诊断 Top-K 重放等独立 unit 任务，基于缓存激活并行执行。

### 3.4 旋转变换与 KV Cache (`src/quantools/transforms/`)
- **旋转变换 (`rotation.py`)**：支持 `hadamard`、`quarot`、`spinquant`。
  - **Stage-0 全局旋转 (`R1`)**：通过 `stage0_transform` 对残差流做全局正交旋转，自动融合到 `embed_tokens`、`lm_head`（含 tied/untied 处理）及各层输入/输出线性投影。
  - **层内局部旋转 (`R2` / `R3` / `R4`)**：`R2` 离线融合到 `v_proj`/`o_proj`，`R3` 作用于注意力头 / KV Cache，`R4` 支持 `down_proj` 在线块状 Hadamard 旋转（`auto_fuse_or_online`）。
- **KV Cache 校准 (`kv_cache.py`)**：支持 `post_rope` / `pre_rope` 挂点，支持 `minmax` / `percentile` / `mse` 观测器与 `tensor` / `token` / `head` / `channel` / `group` / `block`（如 `[16, 64]`）量化粒度。

### 3.5 可插拔量化后端 (`src/quantools/backends/`)
`BackendRegistry` 统一管理后端注册与分派：
- **`native_gptq`**：自研 Hessian 感知 GPTQ 后端。按 `hessian_batch_size` 分块累积 $H = X^T X$，支持 Cholesky 分解阻尼（`dampening_frac`）、`actorder` 列重排、分块误差补偿（`block_size`），以及可选的激活加权 MSE 网格搜索（`mse_clip`）优化 per-channel scale。
- **`native_rtn`**：轻量级 RTN（Round-To-Nearest）量化与动态/静态激活 scale 校准，支持 INT4/INT8/FP8/FP4 及 SM80 兼容路径。
- **`llm_compressor` / `auto_round`**：可选外部后端适配器，将 QuanTools 的 `ResolvedModuleConfig` 映射为对应框架调用。

### 3.6 敏感度诊断、自适应策略与热替换 (`src/quantools/diagnostics/`)
1. **敏感度分析 (`sensitivity.py`, `metrics.py`)**：计算逐层与分组件误差指标（SQNR、Cosine、分块 KL 散度、PPL 变化），并支持 Top-K 端到端重放。
2. **自适应配方生成 (`policy.py`)**：根据异常检测规则自动产出带注释的 `recipe.yaml`（如自动插入旋转变换、回退敏感层位宽或调整 KV 粒度）。
3. **可视化与闭环反馈 (`visualizer.py`, `cli.py`)**：生成 4 张诊断图（逐层敏感度、组件热力图、量化前后精度对比、性能瓶颈）与 `report.html`。`feedback` 子命令消费外部评测 `eval_results.json`，若超出 `eval_gate.max_drop` 则定位 Top-N 归因层，生成补丁配方并支持 `--layers` 局部热替换重算（若涉及 Stage-0 全局旋转变更则强制全量重跑）。

### 3.7 导出、打包与校验 (`src/quantools/export/`)
- **`packer.py`**：INT4 offset-binary（`+8` 偏移打包至 `int32`）、INT8/FP8/FP4 张量打包与反打包。
- **`exporter.py`**：按 unit 写入独立 shard，最终由 rank 0 聚合生成 `model.safetensors.index.json`、带 `quantization_config`（`compressed-tensors` 格式）的 `config.json` 与 `quantools_manifest.json`；显式处理 `lm_head` untie 与 MTP 透传。
- **`validator.py`**：校验配置文件可解析、索引与分片文件完整、无 NaN/Inf、packed weight 与 scale/zero_point 形状一致。
