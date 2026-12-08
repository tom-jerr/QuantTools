from __future__ import annotations

import json
from pathlib import Path

from quantools.cli import load_calibration_tokens
from quantools.data.calibration import normalize_record, render_record, select_and_shuffle_sequences


class _DummyTokenizer:
    chat_template = "dummy"

    def apply_chat_template(self, msgs, tools=None, tokenize=False, add_generation_prompt=False):
        del tokenize, add_generation_prompt
        parts = []
        if tools:
            parts.append(f"<tools>{json.dumps(tools)}</tools>")
        for m in msgs:
            tc = f"<tool_call>{json.dumps(m['tool_calls'])}</tool_call>" if m.get("tool_calls") else ""
            rc = f"<think>{m['reasoning_content']}</think>" if m.get("reasoning_content") else ""
            parts.append(f"<|im_start|>{m['role']}\n{rc}{m['content']}{tc}<|im_end|>")
        return "\n".join(parts)


def test_normalize_and_render_coding_agent_record():
    rec = {
        "tools": [{"type": "function", "function": {"name": "read_file"}}],
        "messages": [
            {"role": "user", "content": "Fix bug"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Inspect code",
                "tool_calls": [{"type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}],
            },
            {"role": "tool", "content": "def f(): pass"},
        ],
    }
    msgs, tools, plain = normalize_record(rec)
    assert plain is None
    assert tools is not None and len(tools) == 1
    assert msgs is not None and msgs[1]["tool_calls"][0]["function"]["arguments"] == {"path": "a.py"}

    rendered = render_record(rec, _DummyTokenizer())
    assert rendered is not None
    assert "<tools>" in rendered and "<think>Inspect code</think>" in rendered and "<tool_call>" in rendered


def test_select_and_shuffle_deterministic_and_zero_pad():
    cands = {
        "math": [
            {"domain": "math", "text": f"m{i}", "input_ids": list(range(1, 30))} for i in range(4)
        ],
        "code": [
            {"domain": "code", "text": f"c{i}", "input_ids": list(range(100, 110))} for i in range(6)
        ],
    }
    sel1, t1 = select_and_shuffle_sequences(cands, {"math": 2, "code": 2}, seq_len=16, min_tokens=8, seed=42, eos_token_id=2)
    sel2, t2 = select_and_shuffle_sequences(cands, {"math": 2, "code": 2}, seq_len=16, min_tokens=8, seed=42, eos_token_id=2)
    assert t1.shape == (4, 16)
    assert (t1 == t2).all()
    assert [s["domain"] for s in sel1] == [s["domain"] for s in sel2]
    assert int((t1 == 0).sum().item()) == 0


def test_cli_load_calibration_tokens_supports_messages_jsonl(tmp_path: Path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"vocab_size": 1000}), encoding="utf-8")
    data = tmp_path / "calib.jsonl"
    data.write_text(
        json.dumps({"messages": [{"role": "user", "content": "hello world"}, {"role": "assistant", "content": "hi there"}]})
        + "\n",
        encoding="utf-8",
    )
    toks = load_calibration_tokens(str(data), model_dir, max_samples=4, seq_len=16)
    assert toks.shape == (1, 16)
    assert int(toks.sum().item()) > 0


def test_calibration_cli_loads_yaml_config(tmp_path: Path, monkeypatch):
    from quantools.data import calibration as calib_mod

    cfg_path = tmp_path / "calib.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "model_path: /models/example",
                "out_prefix: /out/my_calib",
                "samples: 64",
                "seq_len: 512",
                "min_tokens: 128",
                "seed: 7",
                "self_calibrate: true",
                "sources:",
                "  - domain: custom_chat",
                "    repo: org/ds",
                "    config: default",
                "    split: train",
                "    quota: 64",
            ]
        ),
        encoding="utf-8",
    )

    captured: dict[str, object] = {}

    def _fake_build(**kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(calib_mod, "build_chat_agent_calibration", _fake_build)
    rc = calib_mod.main(["--config", str(cfg_path), "--samples", "32"])
    assert rc == 0
    assert captured["model_path"] == "/models/example"
    assert captured["out_prefix"] == Path("/out/my_calib")
    assert captured["total_samples"] == 32
    assert captured["seq_len"] == 512
    assert captured["min_tokens"] == 128
    assert captured["seed"] == 7
    assert captured["self_calibrate"] is True
    assert len(captured["sources"]) == 1
    assert captured["sources"][0].domain == "custom_chat"
