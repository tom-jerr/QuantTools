# QuanTools

面向大规模 Dense 与 MoE LLM 的多机异构量化工具链（PTQ / 诊断 / 旋转变换 / KV Cache 校准 / 热替换回退 / `compressed-tensors` 导出）。

## 核心特性

- **统一拓扑与懒加载 I/O**：基于 `config.json` 与 `safetensors` 索引建立 `LayerUnit` / `TensorRef` 引用，按层、按专家按需读取并解码（支持 BF16/FP16、Block-FP8、NVFP4/packed FP4），避免整模型常驻显存。
- **多机分布式执行**：支持 `layer_stream`（逐层流式前向 + MoE routed expert 分片 + `all_reduce`）与 `pp`（Pipeline Parallel 连续层分段），支持 `rank0_scatter_gather` 与 `shared_posix` 两种存储传输模式。
- **可插拔量化后端**：内置 `native_gptq`（Hessian 感知 GPTQ + 激活加权 MSE scale 搜索）、`native_rtn`，并适配 `llm_compressor`、`auto_round` 外部后端；支持按模块 glob pattern 做混合精度覆盖。
- **旋转与 KV Cache 变换**：支持 QuaRot / Hadamard / SpinQuant（Stage-0 全局 R1 + 层内 R2/R3/R4 自动融合或在线旋转），以及 `post_rope` / `pre_rope` KV Cache 量化（`tensor`/`token`/`head`/`channel`/`group`/`block`）。
- **前向敏感度诊断与闭环热替换**：`diagnose` 生成逐层敏感度报告、4 张诊断图表与自适应 `recipe.yaml`；`feedback` 可根据外部评测门限自动回退 Top-N 异常层并做局部热替换（partial hot-swap）。
- **多领域 PTQ 校准集构造**：内置 `quantools.data.calibration`，支持 5 领域 Chat + Coding Agent 配比、目标模型原生 `chat_template` 渲染、零 padding 序列打包、BF16 Self-Calibration 与 YAML 配置驱动。
- **标准化导出与校验**：导出符合 `compressed-tensors` 规范的分片 safetensors、`model.safetensors.index.json`、`config.json` 与 `quantools_manifest.json`，内置 `CheckpointValidator` 校验完整性与数值健康。

## 快速开始

### 1. 安装

```bash
pip install -e ".[dev]"
# 可选后端：pip install -e ".[llmcompressor,autoround]"
```

### 2. 通过 YAML 构造 PTQ 校准集

复制并修改 [configs/calibration.example.yaml](configs/calibration.example.yaml)：

```bash
python -m quantools.data.calibration --config configs/calibration.example.yaml
```

### 3. 诊断 / 量化 / 校验

```bash
# 方式 A：先诊断生成自适应 recipe 与图表，再量化
quantools diagnose --model /path/to/model --base-scheme w4a8_kv8_head --calib-data ./runs/calib/chat_agent_mix_512x1024.pt --out ./runs/exp1
quantools quantize --recipe ./runs/exp1/recipe.yaml

# 方式 B：直接使用自定义 YAML 配方量化并自动校验
quantools quantize --recipe configs/recipe.example.yaml

# 单独校验导出的 checkpoint
quantools validate --checkpoint ./runs/exp_w8a8_quarot_kv8/output
```

## 文档导航

- [架构设计](docs/architecture.md)：模块分层、核心数据结构、分布式流式引擎、变换与后端插件体系、诊断与导出校验设计。
- [使用指南](docs/usage.md)：CLI 子命令、YAML 配方与覆盖规则、单卡与多机 `torchrun` 运行示例、常用量化配方模板。
- [PTQ 校准集构造指南](docs/ptq-calibration.md)：多领域配比原理、Chat Template 渲染、序列拼接策略、Self-Calibration、YAML 配置与消融实验结论。
- [多机 MoE 权重读取到 PTQ 导出（工程实现说明）](docs/engineering/multinode-moe-ptq.md)：按当前源码逐段说明多机 MoE 的索引定位、通信边界与实现限制。
