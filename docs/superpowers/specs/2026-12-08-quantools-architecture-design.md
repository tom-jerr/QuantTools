# QuanTools 架构设计文档

- **日期**：2026-12-08
- **状态**：Ready for Approval（已通过独立 Reviewer 审查并按用户答复修订）
- **定位**：面向 7B 稠密至 200B–671B+ MoE 大模型的多机多卡异构量化工具链（PTQ 为主，预留 QAT 扩展），适配 A100/A800（SM80）多机集群，原生支持 BF16 / Block-FP8 / FP4 输入权重，统一产出 `compressed-tensors` 权重交由推理引擎团队评测与部署。

---

## 1. 背景与目标（Intent & Why）

在生产环境中对超大规模模型（尤其是 200B–671B+ MoE 模型，如 DeepSeek-V3/R1、Kimi-K2/K3 等）做低比特量化时，直接使用上游 `llm-compressor` 或 `auto-round` 存在四个核心卡点：

1. **多机并行与低显存/无共享存储约束**：集群为 A100/A800（SM80），节点数与集群总显存**不一定大于全模型**，且多机之间**不一定具备共享高速 POSIX 文件系统**。需要以“按层流式卸载 + 分片通信”为主路径，同时利用多机 DDP / MoE 专家并行（EP）/ 独立层并行（LP）加速量化。
2. **输入与输出格式复杂**：输入源模型不仅有 BF16/FP16，还包含原生 **Block-FP8**（如 DeepSeek-V3/R1 的 128×128 `weight_scale_inv`）和 **原生 FP4**（如 Kimi-K3 等带块级 scale 的打包 FP4）；输出则统一为规范、自描述的 **`compressed-tensors`**，并补齐 `llm-compressor` 缺失的多粒度 KV Cache scale 格式（`per-head`、`per-channel`、`group/block-wise`）。
3. **缺乏“精度反馈 + 逐层误差可视化”驱动的异构自适应策略**：不同层/组件敏感度差异悬殊（如 `lm_head`、MoE Router、首尾层、高离群通道）。需要可视化每层的 $\mu$-ratio、权重误差、层输出误差与端到端敏感度，自动标出异常点及处置方案（如对 `lm_head` 及高 $\mu$-ratio 层做旋转量化平滑），并结合引擎团队反馈的下游数据集精度掉点，对异常层做**分钟级局部热替换重跑**。
4. **性能瓶颈可控**：默认复用 `llm-compressor` 与 `auto-round` 的底层算子避免重复造轮子，但当多机通信、IO 或特定算法后端出现性能瓶颈时，架构必须支持无侵入替换为自研 SM80 兼容的高性能快路径（PyTorch / Triton / C++）。

---

## 2. 范围定义（Goals / Non-Goals / Anti-Goals）

### Goals
- **纯权重产出与规范契约**：聚焦产出高质量、自描述的 `compressed-tensors` 权重目录（标准 `config_groups` + 多粒度 KV Cache scale 扩展 + 旋转变换元数据）及完整自检校验器；下游任务精度评测交由引擎团队执行，工具链提供分数导入与回退闭环接口。
- **多格式源模型接入**：原生按层懒加载并按需 GPU 实时反量化 **BF16 / FP16**、**原生 Block-FP8**（如 128×128 `weight_scale_inv`）及 **原生 FP4**（如 NVFP4 / MXFP4 / Kimi-K3 等块级打包 FP4）源权重。
- **全组合量化覆盖**：
  - 权重量化算法：RTN、GPTQ、AWQ、AutoRound、旋转类量化（Hadamard / QuaRot / 块级 SpinQuant，重点覆盖常规层及 `lm_head` 等敏感模块）。
  - 量化对象与组合：权重量化（W）、激活量化（A，静态/动态）、KV Cache 量化（`per-tensor`、`per-token`、`per-head`、`per-channel`、`group`、`block`）及任意合法组合（如 W4A16、W4A8、W8A8、FP8、W4A4 + KV8/KV4）。
- **A100/A800（SM80）多机多卡并行与存储无关性**：
  - 所有 FP8/FP4 量化校准计算基于 SM80 兼容的仿真/BF16 反量化路径，不依赖 SM90 专属硬件 FP8 GEMM；
  - 以**按层流式卸载（Layer-Streaming）**为 P0 主路径（总显存小于全模型亦可跑通），集群总显存充足时可选切至多机 PP；
  - 同时支持**无共享文件系统**（Rank 0 流式 Scatter/Broadcast 层权重 + Gather 量化分片）与**共享 POSIX 文件系统**（各 Rank 零拷贝直读直写）两种存储模式；
  - 支持跨机 DDP 校准、MoE 专家并行（EP）量化、独立层并行（LP）探测与局部热替换。
- **方式 A 诊断可视化与自适应回退**：`诊断出图 + 异构 YAML → 并行量化产出权重 → 引擎团队评测反馈 / 内置 PPL-KL 快检 → 异常层局部热替换`。
- **性能可观测与快路径替换**：逐阶段/逐层耗时、显存、通信与 IO 埋点；支持按配置将任意算法切换为 `backends/native/` 下的自研高性能实现。
- **Phase 2 预留**：架构预留 **QAT**（Block-QAT / FSDP2 Global QAT）与 **MTP 层**扩展口，一期不引入其复杂度。

### Non-Goals
- **不编写推理引擎融合算子，也不内置 671B 生成式基准（如 GSM8K）自回归推理引擎**：量化权重产出后交给引擎团队实测，工具链仅内置单次前向快检（PPL / Logits KL）及外部评测分数回灌接口。
- **一期忽略 MTP 层**：对包含 MTP 模块的模型（如 DeepSeek-V3/R1 的 `model.layers.61.*`），一期默认直接跳过校准与量化（可配置是否原样透传复制或忽略），不在一期手写 MTP 前向块。
- **一期不构建 671B 全模型分布式反向传播引擎**：全模型多机反向传播留给 Phase 2 FSDP2 QAT；一期所有敏感度探测与 SpinQuant 均保持前向或单层块级局部优化。
- **一期不从零重写全部标准量化算法**：优先复用 `llm-compressor` / `auto-round` / `compressed-tensors` 底层算子，仅对缺口插件与实测热点自研快路径。

### Anti-Goals（一旦发生即视为设计失败）
- 引擎团队评测掉点后，为升级 2–5 个敏感层而不得不重跑整套 671B 模型量化。
- 任一阶段假设“集群总显存 ≥ 全模型权重”或“所有节点必定挂载共享高速存储”。
- 在 A100/A800（SM80）上因隐式调用 SM90 专属 FP8 GEMM 算子而崩溃。
- 导出黑盒配方，缺少标注异常点与处置理由的可视化报告和可读 YAML。
- 导出的 `compressed-tensors` 存在 shape/scale 维度不匹配、NaN/Inf 或漏层却未在校验阶段拦截。

---

## 3. 架构方案对比与选型（Approaches）

| 方案 | 核心思路 | 权衡 | 结论 |
|---|---|---|---|
| **方案 1**：`llm-compressor` `oneshot()` 主控 + 外围插件 | 用 `oneshot()` 跑全流程，外挂前置诊断与后置 KV/旋转补丁 | 初期胶水最少，但 `oneshot()` 为单配方顺序整跑，难支持无共享存储 671B 流式编排、跨机 EP/LP、跨引擎逐层混排与单层热替换 | 放弃 |
| **方案 2**：轻量「按层/按块多机编排底座」+ 可插拔后端 | 自研薄编排内核（`torchrun` + 按层懒加载/分发 + 源权重解码器），每层路由至 `llm-compressor` / 原生 `auto-round` / 旋转 / KV 插件或自研快路径，每层独立打包合并 `compressed-tensors` | 多约 30% 编排与导出校验代码；但原生满足 SM80 低显存流式运行、无共享存储、Block-FP8/FP4 输入、671B 跨机 EP/LP、异构混排、单层热替换与快路径替换 | **用户选定** |
| **方案 3**：Fork 并深度二开 `llm-compressor` | 直接魔改 `SequentialPipeline` 与内置 Modifier | 上游 rebase 成本极高，且与原生 `auto-round`、无共享存储流式分发及局部热替换冲突严重 | 放弃 |

---

## 4. 总体架构设计

### 4.1 分层架构与数据流

```mermaid
flowchart TB
    CLI["CLI: diagnose / quantize / feedback / run --auto / validate"]

    subgraph IO["源权重解码与存储抽象 (支持无共享存储)"]
        Store["Storage Transport\nshared_posix | rank0_scatter_gather"]
        Dec["SourceWeightDecoder\nBF16/FP16 | Block-FP8 (scale_inv) | Native FP4 (Kimi-K3等)"]
        Topo["Topology Adapter\nEmbed / Block[0..L-1] (MHA/GQA/MLA, MoE) / FinalNorm / lm_head\n[Phase 1 自动跳过 MTP]"]
    end

    subgraph Orchestrator["薄编排与分布式底座 (torchrun, SM80 兼容)"]
        Dist["Distributed Scheduler\nP0: 按层流式卸载 + DDP校准 + MoE EP + 独立层 LP\n可选: 总显存充足时切 PP"]
        Cache["Activation Cache\n显存直传 / 本地 SHM / 本地 NVMe"]
        Prof["Stage & Layer Profiler\nIO / 通信 / 算子耗时与峰值显存埋点"]
    end

    subgraph Backends["可插拔算法与变换后端 (Registry + Fast-Path Override)"]
        LC["llm-compressor 后端\nRTN / GPTQ / AWQ / FP8 / SmoothQuant"]
        AR["auto-round 后端\nSign-Gradient Block PTQ"]
        ROT["Rotation 插件\nStage-0 全局 R1 | 局部 R2/R3/R4 & lm_head 旋转平滑\n(Hadamard / QuaRot / Block-SpinQuant)"]
        KV["KV Cache 插件\nper-tensor / token / head / channel / group / block / MLA"]
        FAST["Native Fast-Path 扩展槽\n自研 SM80 PyTorch / Triton / C++ 高性能实现"]
    end

    subgraph Adaptive["诊断、可视化与外部评测反馈闭环 (Way A)"]
        Diag["Sensitivity Profiler\nμ-ratio / Weight Err / Output Err / Top-K 精确 E2E KL & PPL"]
        ExtEval["External Eval Feedback Bridge\n导入引擎团队数据集精度 JSON / 可选触发外部命令"]
        Vis["Visualizer\n静态 300DPI PNG + 交互式 HTML (异常点与策略标注 + 前后对比)"]
        Pol["Adaptive Policy Engine\n生成/更新异构 recipe.yaml & 掉点异常层热替换清单"]
    end

    subgraph Export["产物与校验层"]
        Exp["Shard-Level Exporter\n按层打包 compressed-tensors + Rank 0 汇集 + O(1) 索引合并"]
        Val["Checkpoint Validator\nSchema / Shape / NaN / 完整性校验"]
    end

    QAT["[Phase 2 预留] QAT Executor (Block-QAT / FSDP2) & MTP Adapter"]

    CLI --> IO --> Orchestrator
    Orchestrator --> Backends
    Orchestrator --> Prof
    Orchestrator --> Diag --> Vis
    Diag --> Pol
    ExtEval --> Pol
    ExtEval --> Vis
    Pol -->|"recipe.yaml / 热替换层列表"| Orchestrator
    Backends --> Exp --> Val
    Pol -.-> QAT
    QAT -.-> Exp
```

### 4.2 核心模块详细设计

#### 4.2.1 源权重解码器与模型拓扑适配（`quantools/io/` & `quantools/topology/`）
- **多格式源权重实时解码（`SourceWeightDecoder`）**：
  - 读取源目录 `config.json` 与 `model.safetensors.index.json`（不加载权重进内存），按张量/模块自动识别源格式并在单层加载到 GPU 后**按需实时反量化为 BF16（高精度校准或旋转时可局部升 FP32）**：
    - `bf16` / `fp16`：零开销透传；
    - **原生 Block-FP8**（如 DeepSeek-V3/R1：`quant_method: "fp8"`, `weight_block_size: [128, 128]`）：成对读取 `*.weight`（FP8 E4M3）与 `*.weight_scale_inv`，在 SM80 GPU 上用 Triton/PyTorch 块反量化为 BF16；
    - **原生 FP4**（如 Kimi-K3 / NVFP4 / MXFP4 / `compressed-tensors` 打包 FP4）：成对读取打包权重与块级 scale（及可选 global scale），注册可扩展的 `FP4Decoder` 插件在 SM80 GPU 上按块解码为 BF16（具体打包布局通过源 `quantization_config` 自动匹配，并预留自定义模型解码器注册口，如 `kimi_fp4`）。
  - **`ignore` 层的源精度策略**：在 `recipe.yaml` 中支持 `ignore_mode: "preserve_source" | "upcast_bf16"`（默认 `preserve_source`，即未量化层原样保留其源 Block-FP8 / FP4 / BF16 张量与原始 scale，避免无谓膨胀；若某敏感层因源 FP4/FP8 掉点需要提精度，可显式设为 `upcast_bf16`）。
- **零全量加载拓扑解析（`TopologyAdapter`）**：
  - 将模型拆分为有序 `LayerUnit` 列表：`embed` → `decoder_layer.{0..L-1}`（区分 MHA/GQA/MLA 与 Dense MLP / MoE 的 `gate`、`shared_experts`、`experts[0..E-1]`）→ `final_norm` → `lm_head`（自动探测 `tie_word_embeddings`）。
  - **一期 MTP 忽略策略**：自动识别并跳过 MTP 相关权重（如 DeepSeek-V3 的 `model.layers.61.*` 或 `*.mtp.*`），提供配置开关 `passthrough_mtp: "copy" | "drop"`（默认 `"copy"`：原样透传保留张量与索引但不参与校准与量化，避免破坏原 checkpoint 完整性；设为 `"drop"` 则直接剥离）。

#### 4.2.2 存储无关的多机多卡执行引擎（`quantools/distributed/`）
统一基于 `torchrun`（`torch.distributed`，GPU 走 NCCL，小元数据走 Gloo/object gather），严格遵循 **A100/A800（SM80）** 与 **集群总显存可能小于全模型 + 无共享高速存储** 约束：

1. **双存储传输模式（`StorageTransport`）**：
   - `rank0_scatter_gather`（**无共享存储默认模式**）：仅需 Rank 0 能访问源权重与输出目录（或各节点各自只有本地盘）。执行当前 `LayerUnit` 时，Rank 0 按层懒读取源张量：
     - 稠密/Attention 层：Rank 0 经 NCCL/RDMA 广播单层权重（约几百 MB）至各 rank；
     - MoE 路由专家层：Rank 0 **直接按专家分片点对点 Scatter** 给对应负责的 rank（每卡只收几十到几百 MB，不广播全量 256 专家！）；
     - 量化完成后，各 rank 将压缩后的紧凑量化分片回传 Rank 0（或通过 NCCL gather）落盘为 `shards/unit_{idx}.safetensors`。
   - `shared_posix`（当挂载了 Lustre/GPFS/NFS 时一键开启）：各 rank 直接按需 mmap 懒读各自负责的专家/层张量，并直接将结果写入共享目录的独立分片文件，零额外传输。
2. **P0 主执行路径 — 按层流式卸载（Layer-Streaming）+ DDP + MoE EP**：
   - **显存下限极低**：每次仅把 1 个 `LayerUnit`（MoE 层则仅把本 rank 负责的 `E / world_size` 个专家）搬入 GPU 显存，即便集群总显存远小于 671B 也能稳定跑完。
   - **双缓冲异步预取**：在 GPU 算第 $l$ 层时，后台 CPU 线程异步预读/预传输第 $l+1$ 层至 pinned memory，掩盖 IO 与通信延迟。
   - **DDP 校准**：校准集（如 128–512 条样本）按样本均分到各 rank；每层前向后仅对紧凑统计量（Activation min/max、$\mu$-ratio、KV scale 统计、GPTQ Hessian $H = X^\top X$）做一次 `all_reduce`。
   - **MoE 专家并行（EP）量化**：先由所有 rank 共同跑完路由（`gate`）并交换各专家的路由 token 隐状态（或按专家分片收集激活），随后全集群所有 GPU 并行对 `experts[e_start:e_end]` 执行 GPTQ / AWQ / AutoRound，近线性加速 671B MoE 最大耗时环节。
   - **误差传递与独立层并行（LP）的明确分工** *[我方工程决策]*：
     - **首次全量量化**：默认 `error_propagation: true`（按层流式顺序推进，将第 $l$ 层量化后的输出作为第 $l+1$ 层输入，保证 671B 低比特 W4 精度最大化，同时仍享受 DDP + MoE EP 加速）；
     - **敏感度探测 / 局部热替换 / 快速块优化**：采用 `error_propagation: false`（直接从各 rank 本地 SHM/NVMe 缓存的参考隐状态读取目标层输入），支持多机 **LP 独立层并行**与**单层分钟级热替换**；若热替换修改了很靠前的层并希望重新校准后续层，可显式传 `--cascade-downstream`。
   - **可选 PP 模式**：当检测到集群总显存大于模型且用户开启 `forward_mode: "pp"` 时，用于加速全模型前向与 Top-$K$ 端到端 KL 校验。
3. **SM80 计算兼容性保障**：
   - 所有 FP8（E4M3/E5M2）与 FP4 量化校准、假量化仿真、反量化计算均在 SM80 上以 **BF16/FP32 数值模拟 + 定制 Triton/PyTorch 核**执行，禁止隐式依赖 SM90 专属 `fp8_gemm`；量化后的张量按目标 dtype（如 `float8_e4m3fn` 或 int32 packed FP4/INT4）规范编码落盘。

#### 4.2.3 可插拔算法后端与性能快路径（`quantools/backends/`）
所有后端遵循统一 `LayerQuantBackend` 接口并注册在全局 Registry 中：

```python
class LayerQuantBackend(Protocol):
    name: str
    def quantize_unit(
        self,
        unit: LayerUnit,
        calib_inputs: ActivationBatch,
        unit_cfg: UnitQuantConfig,
        dist_ctx: DistContext,
    ) -> QuantizedUnitResult: ...
```

- **`llm_compressor` 后端**：封装层级/模块级 RTN、GPTQ、AWQ、FP8、INT8/INT4 静态与动态激活量化、SmoothQuant。严禁直接调用整模型 `oneshot()`，以单 `LayerUnit` / 单专家组为单位调用并输出标准 `QuantizedUnitResult`。
- **`auto_round` 后端**：直接封装原生 `auto-round` 块级符号梯度优化（暴露 `iters`、`lr`、`batch_size`、`enable_minmax_tuning`、`amp` 等超参），支持 W4A16、W4A8、W8A8、FP8、FP4 等组合。
- **旋转量化平滑插件（`quantools/transforms/rotation.py`）**：
  - **两类显式作用域** *[我方工程决策，解决全局旋转与局部热替换冲突]*：
    1. **Stage-0 全局旋转（`R1` 残差流离线融合）**：在逐层量化前统一施加于残差流（`embed`、各层输入输出、`final_norm`、`lm_head`），属于全局配置，不参与局部热替换；
    2. **层内/在线局部旋转（`R2` 注意力头、`R3`/`R4` 在线旋转、`lm_head` 专项输入旋转、高 $\mu$-ratio 线性层局部平滑）**：严格限定在单个 `LayerUnit` 内，可在敏感度诊断或引擎团队评测掉点后**自由开关与热替换**。
  - **支持算法**：确定性/随机 **Hadamard**、**QuaRot**、以及 **Block-Local SpinQuant**（Phase 1 在单个 `LayerUnit` 内部用块级输出重建损失 $\|f_l(x) - \hat{f}_l(x; R)\|_2^2$ 做 Cayley-SGD 优化，单张 A100/A800 显存轻松容纳，不触发 671B 全模型反向传播）。
  - **`lm_head` 专项平滑**：当 `lm_head` 检出高 $\mu$-ratio 或敏感度异常时，对其施加输入侧正交/分块 Hadamard 旋转 $W_{\text{lm}}' = W_{\text{lm}} R$；若 `tie_word_embeddings=False` 且上游未锁死则可离线融合，否则保留 $W_{\text{lm}}'$ 并在 `compressed-tensors` 元数据中显式声明在线输入变换供推理引擎融合算子消费。
- **多粒度 KV Cache 量化插件（`quantools/transforms/kv_cache.py`）**：
  - 默认在 **post-RoPE 的 Key** 与 **`v_proj` 输出的 Value** 上挂接前向 hook（支持配置 `kv_hook_point: "post_rope" | "pre_rope"`；MLA 架构自动挂接压缩潜变量 `c_KV` 与 `k_pe`）。
  - 完整支持 6 种粒度与 3 种校准 Observer（`minmax` / `percentile` / `mse`），数据类型覆盖 `fp8_e4m3`、`fp8_e5m2`、`int8`、`int4`（对称/非对称）：
    - `tensor`：静态标量 `[1]`
    - `token`：动态在线 per-token（`dynamic: true`，落盘元数据声明）
    - `head`：静态 `[num_kv_heads]`
    - `channel`：静态 `[num_kv_heads, head_dim]`
    - `group`（1D 沿 `head_dim` 分组）：静态 `[num_kv_heads, head_dim // group_size]`（如 `group_size=32/64/128`，亦支持 `dynamic: true`）
    - `block`（2D `[block_t, block_d]` 分块）：**动态在线**按 token-block 计算（`dynamic: true`，元数据声明 `block_shape: [block_t, block_d]`，避免写入依赖固定序列长度的错误静态张量）*[我方修正原初稿矛盾]*
- **性能快路径与可观测埋点（`quantools/backends/native/` + `quantools/telemetry/`）**：
  - `StageProfiler` 自动采集每层的权重加载/解码耗时、跨机 Scatter/AllReduce 通信耗时、算法优化耗时、峰值显存与落盘耗时，产出 JSON 与瓶颈图；
  - 实测发现热点后，直接在 `backends/native/` 下实现同接口的 SM80 PyTorch/Triton/C++ 快路径（如 `native_gptq`、`native_triton_hadamard`、`native_fp4_decoder`），在 `recipe.yaml` 修改 `backend` 字段即可零侵入切换。

#### 4.2.4 敏感度诊断、可视化与外部评测反馈闭环（`quantools/diagnostics/`）
1. **双源指标体系**：
   - **内置逐层诊断指标（Phase 1 纯前向，无 671B 反向传播开销）**：
     - **$\mu$-ratio（离群强度）**：激活与权重的通道峰值-均值比 $\mu\text{-ratio} = \max(|X|) / (\text{mean}(|X|) + \epsilon)$，辅以 P99.9/Mean 与 Kurtosis；
     - **权重误差**：相对 L2 误差 $\|W - \hat{W}\|_F / \|W\|_F$ 与 Weight SQNR（dB）；
     - **层输出误差**：候选量化下单层输出的 MSE、Cosine 相似度与 Output SQNR（dB）；
     - **Top-$K$ 精确端到端敏感度（替代原初稿有零梯度缺陷的 KL 一阶近似）** *[我方修正]*：先通过 1 遍流式前向算出全模型各层的综合异常分（结合 Output SQNR、Weight 误差与 $\mu$-ratio），再仅对排名前 Top-$K$（如默认 $K=8$，含 `lm_head` 与首尾层）的疑似异常层执行**精确单层假量化替换重放**（从第 $l$ 层缓存隐状态重放到 `lm_head`，多机 LP 并行），直接测出真实的最终 Logits 散度 $D_{\text{KL}}(P_{\text{src}} \| P_{\text{q}^{(l)}})$ 与 $\Delta\text{PPL}$。
   - **外部数据集精度门禁（引擎团队闭环）**：
     - 工具链产出 `compressed-tensors` 后交由引擎团队在目标基准集（如 GSM8K、MMLU、LiveCodeBench 等）上实测；
     - 引擎团队回传一份轻量 `eval_results.json`（格式：`{"baseline": {"gsm8k": 0.89}, "quantized": {"gsm8k": 0.865}}`，亦支持配置外部评测触发命令自动拉取），运行 `quantools feedback --eval-results eval_results.json` 即可触发对比出图与掉点异常层升级回退。

2. **可视化报告（`diagnostics/visualizer.py`）**：
   每次诊断与反馈回退自动生成 **300 DPI 静态 PNG** 与 **单文件交互式 HTML（Plotly）**，包含 4 张核心图：
   - **图 1 — 逐层敏感度、误差与自适应策略总览**（同步 X 轴：`Layer 0..L-1`, `lm_head`）：
     - 上栏：Top-$K$ 精确端到端 $D_{\text{KL}}$ / $\Delta\text{PPL}$ & 全层 Output SQNR 曲线；
     - 中栏：$\mu$-ratio（带异常阈值虚线）& Weight 相对误差曲线；
     - 下栏：各层最终分配的量化策略色带（RTN / GPTQ / AWQ / AutoRound / Rotation+W8 / Preserve-Source / BF16）；
     - **显式异常点标注**：在图上直接用箭头与标签指出异常层原因与处置动作（如 `[异常点] lm_head: μ-ratio=42.8, KL=+0.19 → Hadamard 旋转平滑 + W8A8`、`[异常点] L12 Experts: Output SQNR=15.1dB → 升级 AutoRound`、`[异常点] L0/L60: 边界高敏感 → 保留原精度`）。
   - **图 2 — 组件细分热力图**：行维度覆盖 `q/k/v/o_proj`、`kv_cache`、`moe_router`、`shared_expert`、`routed_experts_p95`、`lm_head`，一眼区分误差源。
   - **图 3 — 数据集精度与策略调整前后对比图**：左侧展示引擎团队回传的各数据集基线 vs 初版量化 vs 回退后精度柱状对比；右侧叠加展示调整前后各层输出误差与 KL 曲线，高亮被热替换修复的层。
   - **图 4 — 多机性能剖析图**：逐层展示解码 IO / 跨机通信 / 算子计算耗时堆叠柱状图，直接定位是否需要开发 `backends/native/` 快路径。

3. **自适应策略引擎（`diagnostics/policy.py`）**：
   - 基于绝对阈值 + 鲁棒离群检测（$\text{Median} + k \cdot \text{MAD}$）生成带中文/英文原因注释的可编辑 `recipe.yaml`：
     - 高 $\mu$-ratio / 离群通道（尤其 `lm_head`、`down_proj`）→ 启用 **局部旋转平滑**（Hadamard / QuaRot / Block-SpinQuant）；
     - 高权重误差 / 低输出 SQNR（$\mu$-ratio 正常）→ 算法升级：**RTN → GPTQ / AWQ → AutoRound** 或缩小 `group_size`（128 → 64）；
     - 极高敏感度（首尾层、MoE Router）或引擎评测掉点超容忍阈值 → 精度升级：**W4 → W8 / FP8 → 保留源精度或 BF16**，仅对 Top-$N$ 嫌疑层生成局部热替换清单并重跑对应分片。

#### 4.2.5 `compressed-tensors` 导出契约与校验（`quantools/export/`）
- **混合精度打包格式** *[我方工程决策]*：遵循 `compressed-tensors >= 0.9` 按 `config_groups` 独立声明 `format` 的规范（INT4/FP4 走 `pack-quantized` int32 `weight_packed` + `weight_shape` + `weight_scale`；INT8 走 `int-quantized`；FP8 走 `float-quantized`；BF16/FP16 走 `dense`；保留源格式层透传源字段）。
- **KV Cache 扩展契约**：在 `quantization_config.kv_cache_scheme`（或组内配置）写入 `num_bits`、`type`、`symmetric`、`dynamic`、`strategy`（`tensor | token | head | channel | group | block`）、`group_size` / `block_shape`、`hook_point`（`post_rope | pre_rope`）；静态 scale 张量统一命名为 `{attn_prefix}.k_scale` / `.v_scale`（非对称附带 `_zero_point`，MLA 附带 `.kv_latent_scale` / `.k_pe_scale`），形状与策略严格一致（`block` 2D 与 `token` 为动态在线，不落静态序列维张量）。
- **旋转变换契约**：
  - 离线融合旋转（Stage-0 `R1` 或可融合 `R2`）直接烘焙进权重并在 `quantools_manifest.json` 留档；
  - 在线未融合旋转（`R3`/`R4`、受共享权重约束的 `lm_head` 或局部输入旋转）同时支持两种原语并在 `quantization_config.quantools_transforms` 显式声明：
    1. **解析分块 Hadamard**：`{target, location: "input"|"output", type: "hadamard", block_size: K, sign_seed: ...}`（零额外权重张量）；
    2. **显式正交矩阵**（如 Block-SpinQuant 学习矩阵）：`{target, location, type: "orthogonal", weight_key: "{module}.input_rotation"}`（矩阵作为独立张量写入 safetensors）。
- **分片热替换与强校验（`Validator`）**：
  - 每层独立落盘为 `shards/unit_{idx}.safetensors` + `meta.json`，最终 O(1) 合并 `model.safetensors.index.json` 与 `config.json`；热替换时只覆写变更层分片并重建索引，耗时分钟级。
  - `quantools validate` 强制核查：无 NaN/Inf、scale 维度与策略严格匹配、无悬空/遗漏 key、`config_groups` 无冲突覆盖、离线/在线旋转声明自洽。

#### 4.2.6 Phase 2 预留接口（QAT & MTP）
- **QAT**：`recipe.yaml` 的量化描述与 `export/` 导出器天然兼容假量化（FakeQuant + STE），后续新增 `quantools/qat/`（Block-QAT 复用现有 `LayerUnit` 编排，FSDP2 Global QAT 独立训练入口）即可无缝复用同一导出与校验契约。
- **MTP**：`TopologyAdapter` 预留 `MTPUnit` 注册类型，待后续目标模型确认 MTP 前向规范后再挂接其校准与旋转逻辑。

---

## 5. CLI 与端到端工作流（Way A）

```bash
# 1. 多机敏感度探测 + 出图（PNG + HTML）+ 生成初始异构配方 recipe.yaml
torchrun --nnodes=4 --nproc_per_node=8 -m quantools.cli diagnose \
  --model /data/DeepSeek-V3 \
  --storage rank0_scatter_gather \
  --base-scheme w4a8_kv8_head \
  --calib-data ultrachat \
  --out ./runs/dsv3_exp1

# 2. （可选）查看 ./runs/dsv3_exp1/report.html 异常点标注并微调 recipe.yaml

# 3. 多机并行量化，产出 compressed-tensors 权重并自动执行 validate 校验
torchrun --nnodes=4 --nproc_per_node=8 -m quantools.cli quantize \
  --recipe ./runs/dsv3_exp1/recipe.yaml

# 4. 将 ./runs/dsv3_exp1/output 交给引擎团队在下游数据集评测，拿到 eval_results.json 后回灌：
#    自动生成前后对比图；若超掉点阈值则输出升级配方并仅热替换 Top-N 异常层
torchrun --nnodes=4 --nproc_per_node=8 -m quantools.cli feedback \
  --run-dir ./runs/dsv3_exp1 \
  --eval-results ./eval_results.json \
  --auto-patch

# 也可对单次运行一键串联（诊断 -> 量化 -> 校验，并支持通过 --eval-cmd 自动调用外部引擎评测）
torchrun --nnodes=4 --nproc_per_node=8 -m quantools.cli run --auto \
  --model /data/DeepSeek-V3 \
  --config ./configs/dsv3_w4a8.yaml
```

---

## 6. 留给 Builder 的实现自由度与我方工程决策汇总

### 留给实现阶段（Builder）决定的细节
- Python 包管理（`pyproject.toml` / `uv` / `pip`）、依赖版本探测与缺失后端的友好报错提示；
- 图表视觉配色、Plotly 交互模板与 HTML 样式；
- 本地单元测试与合成 `TinyMoEModel`（支持模拟 BF16 / Block-FP8 / FP4 输入与单机模拟多 rank）的目录组织。

### 本文档中我方做出的工程决策（请审阅时核对）
1. **Phase 1 纯前向 / 块级优化边界**：一期不建 671B 全模型分布式反向传播；敏感度探测改用“全层前向指标 + Top-$K$ 精确假量化重放算真实 KL/PPL”（修正了初稿 KL 零梯度问题），`SpinQuant` 采用单层块级重建损失优化。
2. **误差传递与热替换分工**：首次全量量化默认 `error_propagation: true`（流式顺序 + DDP + MoE EP 保精度）；独立层并行探测与局部热替换默认基于缓存参考激活（`error_propagation: false`，可选 `--cascade-downstream`）。
3. **全局 `R1` 与局部旋转分层**：离线残差流旋转 `R1` 作为 Stage-0 全局配置（不参与局部热替换）；`R2`/`R3`/`R4` 与 `lm_head` 旋转为单层局部/在线配置，支持按层自由热替换。
4. **`compressed-tensors` 二进制与 KV 数学语义**：采用 `compressed-tensors >= 0.9` 按组声明 `format` 的混合打包规范；KV Cache 默认在 **post-RoPE K** 上校准，1D `group` 为静态 scale、2D `block` 为动态在线声明；在线旋转同时支持零张量解析分块 Hadamard 与独立落盘正交矩阵张量。
5. **一期 MTP 默认策略**：默认 `passthrough_mtp: "copy"`（原样透传不量化），可配 `"drop"` 剥离；`ignore` 层默认 `preserve_source`（原样保留源 Block-FP8/FP4/BF16 精度），可配 `upcast_bf16`。
6. **无共享存储主链路**：采用 `rank0_scatter_gather`（Rank 0 懒读单层并按专家分片 Scatter、回收压缩分片落盘）作为无共享存储下的默认方案，挂载共享存储时可一键切 `shared_posix`。
