# QuanTools 使用指南

## 1. 环境安装

要求 Python >= 3.10 与 PyTorch：

```bash
pip install -e ".[dev]"

# 可选：安装外部量化后端
pip install -e ".[llmcompressor]"
pip install -e ".[autoround]"
```

安装完成后可通过 `quantools` 或 `python -m quantools.cli` 调用。

## 2. CLI 子命令总览

| 子命令 | 作用 | 关键参数 |
|---|---|---|
| `quantools diagnose` | 前向敏感度诊断，输出 `metrics.json`、4 张图表、HTML 报告与自适应 `recipe.yaml` | `--model`, `--base-scheme`, `--calib-data`, `--out`, `--calib-samples`, `--top-k-e2e` |
| `quantools quantize` | 按 `recipe.yaml` 执行全量 PTQ 或对指定层做局部热替换，并自动运行结构校验 | `--recipe`, `--layers`, `--cascade-downstream` |
| `quantools feedback` | 读取外部评测 `eval_results.json`，按门限生成回退配方，可选 `--auto-patch` 热替换 | `--run-dir`, `--eval-results`, `--auto-patch` |
| `quantools run` | 一键串联 `diagnose -> quantize -> validate`（可选 `--eval-cmd` 自动闭环） | `--auto`, `--model`, `--config`, `--eval-cmd`, `--out` |
| `quantools validate` | 校验已导出 `compressed-tensors` checkpoint 的文件完整性与数值健康 | `--checkpoint` |

校准集构造工具则通过模块入口调用：

```bash
python -m quantools.data.calibration --config configs/calibration.example.yaml
```

## 3. YAML 配方结构与路径传递

QuanTools 推荐将所有模型路径、输出路径、校准集路径及量化参数集中在 YAML 中管理，避免脚本中硬编码绝对路径。完整模板见 [configs/recipe.example.yaml](../configs/recipe.example.yaml) 与 [configs/calibration.example.yaml](../configs/calibration.example.yaml)。

### 核心字段说明 (`recipe.yaml`)

```yaml
version: 1
model_path: /path/to/model                 # 源 HuggingFace / safetensors 目录
output_dir: ./runs/exp1/output             # 导出 checkpoint 目录
storage: rank0_scatter_gather              # rank0_scatter_gather | shared_posix
forward_mode: layer_stream                 # layer_stream | pp
passthrough_mtp: copy                      # copy | drop
ignore_mode: preserve_source               # preserve_source | upcast_bf16
error_propagation: true                    # true: 逐层传播量化仿真误差
calib_data: ./runs/calib/mix.pt            # .pt / .jsonl / .json / .parquet / synthetic
calib_samples: 128

stage0_transform:                          # 可选：全局 R1 旋转
  type: rotation
  method: quarot                           # hadamard | quarot | spinquant
  scope: stage0_global
  block_size: 1024
  mode: auto_fuse_or_online                # auto_fuse_or_online | offline_only | online_only
  seed: 0

defaults:                                  # 全局默认量化方案
  backend: native_gptq                     # native_gptq | native_rtn | llm_compressor | auto_round
  algorithm: gptq
  w_bits: 8
  w_type: int                              # int | float
  w_symmetric: true
  w_strategy: channel                      # tensor | channel | group
  a_bits: 8                                # 置空 (null) 即为 Weight-Only (如 W4A16)
  a_type: int
  a_dynamic: true
  a_strategy: token
  extra:
    dampening_frac: 0.01
    block_size: 128
    actorder: true
    mse_clip: true
    mse_min_shrink: 0.75
    mse_grid_steps: 21
    hessian_batch_size: 4

kv_cache:                                  # 可选：KV Cache 量化
  bits: 8
  type: int
  symmetric: true
  dynamic: true
  strategy: block                          # tensor | token | head | channel | group | block
  block_shape: [16, 64]
  hook_point: post_rope                    # post_rope | pre_rope
  observer: percentile                     # minmax | percentile | mse
  percentile: 99.9

overrides:                                 # 按顺序匹配 fnmatch glob pattern
  - pattern: model.embed_tokens
    reason: Keep embedding in BF16 with Stage-0 R1 fused
    scheme:
      ignore: true
  - pattern: model.layers.*
    transform:
      type: rotation
      method: quarot
      scope: unit_local
      block_size: 128
      mode: auto_fuse_or_online
      seed: 0

eval_gate:
  max_drop: 0.015
  top_n_patch: 4
  max_fallback_rounds: 3
```

### 校准数据输入格式 (`calib_data`)

`load_calibration_tokens` 支持以下输入：
- **预编码 `.pt` 张量**：`[N, seq_len]` 的 `int64` token ID 张量（推荐，零重复分词开销）。
- **`.jsonl` / `.json` / `.parquet`**：支持 `input_ids`、`messages` / `conversations`（自动调用目标模型 `chat_template` 渲染）或纯文本字段（`text` / `prompt` / `content` / `instruction`）。
- **`synthetic`**：仅用于冒烟测试的随机 token 序列（**不要用于正式 PTQ**）。

## 4. 典型使用场景

### 4.1 单卡 W8A8 + QuaRot + INT8 Block KV Cache

```bash
# 1. 构造校准集
python -m quantools.data.calibration --config configs/calibration.example.yaml

# 2. 执行量化并自动结构校验
quantools quantize --recipe configs/recipe.example.yaml
```

### 4.2 单卡 W4A16 Weight-Only GPTQ + QuaRot

在 `recipe.yaml` 中将 `defaults` 设为：
- `w_bits: 4`、`w_strategy: channel`（或 `group` + `group_size: 128`）、`a_bits: null`；
- 移除 `kv_cache`；
- 在 `overrides` 中忽略 `model.embed_tokens` 与 `lm_head`（`scheme: {ignore: true}`）。

### 4.3 诊断 -> 量化 -> 局部热替换闭环

```bash
# 1. 诊断并生成建议配方
quantools diagnose \
  --model /path/to/model \
  --base-scheme w4a8_kv8_head \
  --calib-data ./runs/calib/chat_agent_mix_512x1024.pt \
  --out ./runs/diag_run

# 2. 按诊断生成的 recipe 量化
quantools quantize --recipe ./runs/diag_run/recipe.yaml

# 3. 外部评测产出 eval_results.json 后，触发自动回退与局部热替换
quantools feedback \
  --run-dir ./runs/diag_run \
  --eval-results ./runs/diag_run/eval_results.json \
  --auto-patch
```

也可直接手动热替换指定层：

```bash
quantools quantize \
  --recipe ./runs/diag_run/recipe.yaml \
  --layers model.layers.0,model.layers.27 \
  --cascade-downstream
```

### 4.4 多机 MoE PTQ (`torchrun`)

在每个节点上执行（设置各自的 `NODE_RANK` 与统一的 `MASTER_ADDR`）：

```bash
torchrun \
  --nnodes=2 \
  --nproc_per_node=8 \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port=29500 \
  -m quantools.cli quantize \
  --recipe /shared/quantools/recipe.yaml
```

多机文件可见性、MoE 专家分片与 `rank0_scatter_gather` / `shared_posix` 差异详见 [多机 MoE 权重读取到 PTQ 导出](engineering/multinode-moe-ptq.md)。

## 5. 输出产物说明

量化完成后，`output_dir` 包含：
- `shards/unit_*.safetensors`（或整合后的分片）与 `model.safetensors.index.json`
- `config.json`（含 `quantization_config`，遵循 `compressed-tensors` 规范）
- `quantools_manifest.json`（记录配方摘要、单元分片、忽略项、旋转变换元数据与告警）
- 若运行了 `diagnose` / `feedback`，运行目录还包含 `metrics.json`、`decisions.json`、`profiler.json`、`chart1..4.png` 与 `report.html`。
