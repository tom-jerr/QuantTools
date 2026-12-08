# PTQ 校准集构造指南

在后训练量化（尤其是 GPTQ 这类依赖激活二阶统计 $H = X^T X$ 的算法，以及低位宽 W4A16 / W8A8+KV8 场景）中，校准集直接决定了权重误差补偿与离群值缩放的方向。本文说明 QuanTools 校准集模块（`src/quantools/data/calibration.py`）的设计原则、多领域配比、YAML 驱动构造方法与实测消融结论。

## 1. 为什么不能只用 WikiText-2 / C4？

传统学术 PTQ 常用 WikiText-2 或 C4 纯文本做校准，但在面向现代 Chat / Reasoning / Coding / Agent 模型时存在明显分布失配：

1. **特殊控制符与对话结构缺失**：`<|im_start|>`、`<|im_end|>`、`<think>...</think>`、`<tool_call>...</tool_call>` 与 JSON Schema 等高频结构在纯百科语料中几乎不出现，导致与这些 token 强相关的注意力头与 FFN 通道在 Hessian 中权重偏低。
2. **领域激活分布偏差**：代码缩进/符号、数学长链推理与多轮对话的激活通道方差分布与维基百科差异显著；在 W4A16 下，这种偏差会直接放大为生成任务掉点。
3. **Padding 浪费与截断失真**：短样本大量填充 `<pad>` 会污染统计量；而随意截断则会破坏完整对话/工具调用闭合结构。

## 2. 内置 5 领域 Chat + Coding Agent 配比

`DEFAULT_CHAT_AGENT_SOURCES` 默认构造 **512 条 × 1024 tokens** 的多领域校准集，兼顾推理、编码、工具调用、通用对话与中文多语场景：

| 领域 | 默认配额（512 基准） | 占比 | 默认数据源（HuggingFace） |
|---|---:|---:|---|
| 数学与长链推理 (`math_reasoning`) | 128 | 25.0% | `open-thoughts/OpenThoughts3-1.2M` (`domain=math`) |
| 代码推理 + Code-Agent + 代码语料 (`code_reasoning` / `coding_agent` / `coding_corpus`) | 44 + 64 + 20 = 128 | 25.0% | `OpenThoughts3-1.2M` (`code`)、`openbmb/UltraData-SFT-Agent-2609` (`Code-Agent`)、`RESMP-DEV/ptq-calibration-corpus` |
| 工具调用与 JSON Agent (`agent_tool_call` / `agent_json_mode`) | 72 + 30 = 102 | 19.9% | `NousResearch/hermes-function-calling-v1` (`func_calling` + `json_mode_agentic`) |
| 通用多轮对话 (`general_chat_nm` / `general_chat_uc`) | 63 + 40 = 103 | 20.1% | `neuralmagic/calibration`、`HuggingFaceH4/ultrachat_200k` |
| 中文与多语语义 (`chinese_chat` / `multilingual_semantic`) | 35 + 16 = 51 | 10.0% | `m-a-p/COIG-CQIA` (`zhihu`)、`bartowski/calibration_data_v5` |

当 `--samples`（或 YAML 中的 `samples`）不是 512 时，各领域配额会自动按比例缩放并四舍五入，保证总样本数严格等于目标值。

## 3. 构造流水线设计

`build_chat_agent_calibration()` 执行以下 5 个步骤：

1. **结构化归一化 (`normalize_record`)**：兼容 `messages`、ShareGPT `conversations`（`from`/`value`）、`tools` 定义与纯文本字段，统一角色映射（`human -> user`、`gpt -> assistant`、`function/observation -> tool`）。
2. **原生 Chat Template 渲染 (`render_record`)**：加载目标模型目录的 `AutoTokenizer`，调用 `tokenizer.apply_chat_template(messages, tools=tools, tokenize=False)`，确保校准序列的特殊 token 与推理部署时完全一致。
3. **长度过滤与确定性去重采样 (`select_and_shuffle_sequences`)**：
   - 过滤短于 `min_tokens`（默认 256）的低信息量样本；
   - 对长样本做确定性切片，对不足 `seq_len`（默认 1024）的样本以 `eos_token_id` 拼接打包（**零 padding**），确保每个位置都是有效激活；
   - 按固定 `seed` 全局打乱，避免同一领域样本连续聚集在单个 Hessian batch 中。
4. **可选 BF16 Self-Calibration (`self_calibrate: true`)**：保留对话/工具调用的 prompt 前缀（截断至首个 assistant 回复起始标记），用**目标模型自身（BF16）**贪心生成回复并拼接至 `seq_len`。这能将外部语料的“他源回复分布”对齐到目标模型自身的“自源输出分布”，减少推理时的分布漂移。
5. **三件套落盘**：同时写出 `<out_prefix>.pt`（`[N, seq_len]` `int64` 张量，供 `quantools` 直接加载）、`<out_prefix>.jsonl`（可读文本与来源标注，便于审计）和 `<out_prefix>.meta.json`（配比统计、平均 token 数、打包比例、随机种子）。

## 4. 使用 YAML 构造校准集

推荐使用 YAML 管理路径与参数（模板见 [configs/calibration.example.yaml](../configs/calibration.example.yaml)）：

```yaml
model_path: /path/to/Qwen3-0.6B
out_prefix: ./runs/calib/chat_agent_mix_512x1024
samples: 512
seq_len: 1024
min_tokens: 256
seed: 42
self_calibrate: false
self_calib_max_new_tokens: 512
# 可选：自定义 sources 列表以替换默认的 5 领域数据源
```

运行命令（CLI 参数可按需覆盖 YAML 同名字段）：

```bash
# 按 YAML 完整构造
python -m quantools.data.calibration --config configs/calibration.example.yaml

# 临时覆盖样本数并开启 Self-Calibration
python -m quantools.data.calibration \
  --config configs/calibration.example.yaml \
  --samples 128 \
  --self-calibrate
```

随后在 `recipe.yaml` 中直接引用生成的 `.pt` 文件：

```yaml
calib_data: ./runs/calib/chat_agent_mix_512x1024.pt
calib_samples: 128
```

## 5. Qwen3-0.6B 消融实验观察

在 Qwen3-0.6B 上使用 `native_gptq` + QuaRot 进行校准集消融（统一 64 条 × 1024 tokens，评测集为严格 held-out 的 HumanEval 50 题、Tool-Calling 48 题与 GSM8K 50 题）：

| 配置 | HumanEval pass@1 | Tool-Calling full_call | GSM8K acc |
|---|---:|---:|---:|
| BF16 Native（基线） | 0.48 | 0.7083 | 0.54 |
| W8A8 + KV8 (`ChatAgentMix`) | 0.48 | 0.7083 | 0.52 |
| W4A16 (`WikiText-2`) | 0.24 | 0.6667 | 0.34 |
| W4A16 (`NeuralMagic`) | 0.48 | 0.6458 | 0.32 |
| W4A16 (`RESMP`) | 0.40 | 0.7083 | 0.26 |
| W4A16 (`ChatAgentMix`) | 0.44 | 0.5833 | 0.44 |
| W4A16 (`ChatAgentSelfCalib`) | **0.58** | 0.6458 | 0.34 |

**实践结论：**
- **W8A8 + QuaRot + KV8**：量化冗余度较高，配合多领域校准集可在 Coding / Tool-Calling / Math 上基本追平 BF16（并在 FInfer W8A8 引擎上实测达到与 BF16 接近的 agentic 指标）。
- **W4A16（低位宽）对校准集高度敏感**：纯 WikiText-2 在 HumanEval 上从 0.48 暴跌至 0.24；而多领域 `ChatAgentMix` 显著拉回 GSM8K（0.44 vs 0.34/0.32/0.26）和 HumanEval（0.44），开启 BF16 Self-Calibration 后代码与工具调用格式进一步受益，但需注意控制自生成截断长度以防数学长链推理被提前截断。

## 6. 防泄漏与工程最佳实践

- **严格切分偏移量（offset）**：校准集采样与 held-out 评测集必须使用互不重叠的 `split` 或足够大的 `offset` 间隔，并在 `.meta.json` 中记录来源与区间。
- **与目标模型绑定**：不同模型家族的 tokenizer 和 `chat_template` 不同，**切勿跨模型家族复用已编码的 `.pt` 校准文件**；更换模型时请重新执行 `calibration.py`。
- **样本数与序列长度建议**：日常快速验证可用 `64 × 1024`；正式发布 W8A8 建议 `128 × 1024`，W4A16 / MoE（确保冷门专家也被激活）建议 `256–512 × 1024`。
