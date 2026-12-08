from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml


_ROLE_MAP = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "system": "system",
    "tool": "tool",
    "function": "tool",
    "observation": "tool",
}


@dataclass(frozen=True)
class DomainSource:
    domain: str
    repo: str
    config: str
    split: str
    quota: int
    offset: int = 0
    fetch_factor: float = 2.5
    filter_field: str | None = None
    filter_value: str | None = None


# 512-sample Chat + Coding Agent PTQ calibration recipe:
# - Math & Reasoning (<think>):    128 (25.0%)
# - Coding & SWE / Code-Agent:     128 (25.0%)  [OpenThoughts code + UltraData Code-Agent + RESMP coding/tech]
# - Agent / Tool-Calling / JSON:   102 (19.9%)  [Hermes func_calling + Hermes json_mode_agentic]
# - General Multi-Turn Chat:       103 (20.1%)  [neuralmagic/calibration + UltraChat train_sft]
# - Chinese / Multilingual:         51 (10.0%)  [COIG-CQIA zhihu + Bartowski v5 semantic]
DEFAULT_CHAT_AGENT_SOURCES: tuple[DomainSource, ...] = (
    DomainSource(
        domain="math_reasoning",
        repo="open-thoughts/OpenThoughts3-1.2M",
        config="default",
        split="train",
        quota=128,
        offset=400000,
        fetch_factor=1.5,
        filter_field="domain",
        filter_value="math",
    ),
    DomainSource(
        domain="code_reasoning",
        repo="open-thoughts/OpenThoughts3-1.2M",
        config="default",
        split="train",
        quota=44,
        offset=200000,
        fetch_factor=1.8,
        filter_field="domain",
        filter_value="code",
    ),
    DomainSource(
        domain="coding_agent",
        repo="openbmb/UltraData-SFT-Agent-2609",
        config="Code-Agent",
        split="train",
        quota=64,
        offset=0,
        fetch_factor=1.6,
    ),
    DomainSource(
        domain="coding_corpus",
        repo="RESMP-DEV/ptq-calibration-corpus",
        config="default",
        split="calibration",
        quota=20,
        offset=0,
        fetch_factor=1.5,
    ),
    DomainSource(
        domain="agent_tool_call",
        repo="NousResearch/hermes-function-calling-v1",
        config="func_calling",
        split="train",
        quota=72,
        offset=0,
        fetch_factor=2.0,
    ),
    DomainSource(
        domain="agent_json_mode",
        repo="NousResearch/hermes-function-calling-v1",
        config="json_mode_agentic",
        split="train",
        quota=30,
        offset=0,
        fetch_factor=2.5,
    ),
    DomainSource(
        domain="general_chat_nm",
        repo="neuralmagic/calibration",
        config="LLM",
        split="train",
        quota=52,
        offset=0,
        fetch_factor=3.5,
    ),
    DomainSource(
        domain="general_chat_ultra",
        repo="HuggingFaceH4/ultrachat_200k",
        config="default",
        split="train_sft",
        quota=51,
        offset=0,
        fetch_factor=2.0,
    ),
    DomainSource(
        domain="chinese_chat",
        repo="m-a-p/COIG-CQIA",
        config="zhihu",
        split="train",
        quota=31,
        offset=0,
        fetch_factor=3.0,
    ),
    DomainSource(
        domain="multilingual_general",
        repo="lemon07r/bartowski-imatrix-v5-semantic",
        config="default",
        split="train",
        quota=20,
        offset=0,
        fetch_factor=3.0,
    ),
)


def _normalize_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_calls, list):
        return []
    out: list[dict[str, Any]] = []
    for tc in raw_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                parsed = json.loads(args)
                if isinstance(parsed, dict):
                    args = parsed
            except json.JSONDecodeError:
                pass
        out.append({"type": "function", "function": {"name": name, "arguments": args}})
    return out


def _normalize_tools(raw_tools: Any) -> list[dict[str, Any]] | None:
    if raw_tools is None:
        return None
    if isinstance(raw_tools, str):
        stripped = raw_tools.strip()
        if not stripped:
            return None
        try:
            raw_tools = json.loads(stripped)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw_tools, list) or not raw_tools:
        return None
    valid = [t for t in raw_tools if isinstance(t, dict)]
    return valid or None


def normalize_record(record: Any) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]] | None, str | None]:
    """Normalize heterogeneous HF/local records into (messages, tools, plain_text)."""
    if isinstance(record, str):
        return None, None, record

    if not isinstance(record, dict):
        return None, None, None

    tools = _normalize_tools(record.get("tools"))

    raw_msgs = record.get("messages") or record.get("conversations")
    if isinstance(raw_msgs, list) and raw_msgs:
        msgs: list[dict[str, Any]] = []
        for item in raw_msgs:
            if not isinstance(item, dict):
                continue
            raw_role = str(item.get("role") or item.get("from") or "").strip().lower()
            role = _ROLE_MAP.get(raw_role)
            if role is None:
                continue
            content = item.get("content") if "content" in item else item.get("value", "")
            content_str = "" if content is None else str(content)
            msg: dict[str, Any] = {"role": role, "content": content_str}

            reasoning = item.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning.strip():
                msg["reasoning_content"] = reasoning

            tc = _normalize_tool_calls(item.get("tool_calls"))
            if tc:
                msg["tool_calls"] = tc

            msgs.append(msg)

        if msgs:
            # Avoid injecting tools twice when system prompt already embeds <tools>.
            if tools and msgs[0]["role"] == "system" and "<tools>" in msgs[0]["content"]:
                tools = None
            return msgs, tools, None

    if "instruction" in record and ("output" in record or "response" in record):
        instr = str(record.get("instruction") or "").strip()
        inp = str(record.get("input") or "").strip()
        out = str(record.get("output") or record.get("response") or "").strip()
        user_text = f"{instr}\n\n{inp}" if inp else instr
        if user_text and out:
            return (
                [{"role": "user", "content": user_text}, {"role": "assistant", "content": out}],
                None,
                None,
            )

    for key in ("text", "content", "prompt"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return None, None, val

    return None, None, None


def render_record(record: Any, tokenizer: Any | None) -> str | None:
    """Render a record using the target model's chat template when conversational."""
    msgs, tools, plain = normalize_record(record)
    if msgs is not None:
        if tokenizer is not None and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            try:
                kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": False}
                if tools:
                    kwargs["tools"] = tools
                return str(tokenizer.apply_chat_template(msgs, **kwargs))
            except Exception:
                # Retry without tools if a record's tool schema violates strict Jinja checks.
                try:
                    return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))
                except Exception:
                    pass
        parts: list[str] = []
        for m in msgs:
            body = m["content"]
            if m.get("reasoning_content"):
                body = f"<think>\n{m['reasoning_content']}\n</think>\n{body}"
            if m.get("tool_calls"):
                tc_blocks = "\n".join(
                    f"<tool_call>\n{json.dumps(tc['function'], ensure_ascii=False)}\n</tool_call>"
                    for tc in m["tool_calls"]
                )
                body = f"{body}\n{tc_blocks}".strip()
            parts.append(f"<|im_start|>{m['role']}\n{body}<|im_end|>")
        return "\n".join(parts)

    if plain is not None:
        return plain
    return None


def fetch_hf_rows(
    repo: str,
    config: str,
    split: str,
    offset: int,
    count: int,
    *,
    batch_size: int = 100,
    timeout: float = 20.0,
    max_retries: int = 6,
) -> list[dict[str, Any]]:
    """Fetch rows from HuggingFace Datasets Server REST API using stdlib urllib."""
    rows: list[dict[str, Any]] = []
    cur = offset
    remaining = count
    while remaining > 0:
        take = min(batch_size, remaining)
        qs = urllib.parse.urlencode(
            {"dataset": repo, "config": config, "split": split, "offset": cur, "length": take}
        )
        url = f"https://datasets-server.huggingface.co/rows?{qs}"
        payload = None
        for attempt in range(max_retries):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "QuanTools/0.1"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                if attempt + 1 >= max_retries:
                    raise
                if exc.code == 429:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    wait_s = float(retry_after) if retry_after and retry_after.isdigit() else (4.0 * (attempt + 1))
                    time.sleep(min(wait_s, 30.0))
                else:
                    time.sleep(1.5 * (attempt + 1))
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                if attempt + 1 >= max_retries:
                    raise
                time.sleep(1.5 * (attempt + 1))
        batch = payload.get("rows", []) if isinstance(payload, dict) else []
        if not batch:
            break
        rows.extend(item["row"] for item in batch if isinstance(item, dict) and "row" in item)
        if len(batch) < take:
            break
        cur += len(batch)
        remaining -= len(batch)
        time.sleep(0.25)
    return rows


def select_and_shuffle_sequences(
    candidates_by_domain: dict[str, list[dict[str, Any]]],
    quotas: dict[str, int],
    *,
    seq_len: int,
    min_tokens: int,
    seed: int = 42,
    eos_token_id: int = 0,
) -> tuple[list[dict[str, Any]], torch.Tensor]:
    """Apply length filtering, zero-padding packing for short remainders, round-robin selection, and deterministic shuffle."""
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []

    for domain, quota in quotas.items():
        pool = list(candidates_by_domain.get(domain, []))
        # Deduplicate by rendered text hash before selection.
        seen_hashes: set[str] = set()
        deduped: list[dict[str, Any]] = []
        for item in pool:
            h = hashlib.sha256(item["text"].encode("utf-8")).hexdigest()[:16]
            if h not in seen_hashes:
                seen_hashes.add(h)
                deduped.append(item)

        # Prefer full-length (>= seq_len) trajectories first to avoid padding dilution;
        # then pack medium (>= min_tokens) samples end-to-end with EOS separator if needed.
        long_items = [x for x in deduped if len(x["input_ids"]) >= seq_len]
        mid_items = [x for x in deduped if min_tokens <= len(x["input_ids"]) < seq_len]

        chosen: list[dict[str, Any]] = []
        for item in long_items:
            if len(chosen) >= quota:
                break
            chosen.append(
                {
                    **item,
                    "orig_tokens": len(item["input_ids"]),
                    "input_ids": item["input_ids"][:seq_len],
                    "packed": False,
                }
            )

        if len(chosen) < quota and mid_items:
            buf_ids: list[int] = []
            buf_texts: list[str] = []
            for item in mid_items:
                if len(chosen) >= quota:
                    break
                if buf_ids:
                    buf_ids.append(eos_token_id)
                buf_ids.extend(item["input_ids"])
                buf_texts.append(item["text"])
                while len(buf_ids) >= seq_len and len(chosen) < quota:
                    chunk_ids = buf_ids[:seq_len]
                    buf_ids = buf_ids[seq_len:]
                    chosen.append(
                        {
                            "domain": domain,
                            "source": item.get("source", domain),
                            "text": "\n".join(buf_texts),
                            "orig_tokens": len(chunk_ids),
                            "input_ids": chunk_ids,
                            "packed": True,
                        }
                    )
                    buf_texts = [item["text"]] if buf_ids else []

        selected.extend(chosen)

    rng.shuffle(selected)
    tensor = torch.tensor([x["input_ids"] for x in selected], dtype=torch.long)
    return selected, tensor


def _compute_stats(selected: list[dict[str, Any]], seq_len: int) -> dict[str, Any]:
    by_domain: dict[str, int] = {}
    orig_lens: list[int] = []
    hits = {"im_start": 0, "think": 0, "tool_call": 0, "tools_tag": 0, "code_fence": 0, "packed": 0}
    for item in selected:
        d = str(item.get("domain", "unknown"))
        by_domain[d] = by_domain.get(d, 0) + 1
        orig_lens.append(int(item.get("orig_tokens", seq_len)))
        txt = item.get("text", "")
        if "<|im_start|>" in txt:
            hits["im_start"] += 1
        if "<think>" in txt:
            hits["think"] += 1
        if "<tool_call>" in txt:
            hits["tool_call"] += 1
        if "<tools>" in txt:
            hits["tools_tag"] += 1
        if "```" in txt:
            hits["code_fence"] += 1
        if item.get("packed"):
            hits["packed"] += 1
    orig_lens.sort()
    n = max(len(orig_lens), 1)
    return {
        "num_samples": len(selected),
        "seq_len": seq_len,
        "padding_tokens": 0,
        "domain_counts": by_domain,
        "orig_token_min": orig_lens[0] if orig_lens else 0,
        "orig_token_median": orig_lens[n // 2] if orig_lens else 0,
        "orig_token_p90": orig_lens[int(0.9 * (n - 1))] if orig_lens else 0,
        "feature_hits": hits,
    }


def _self_calibrate_records(
    records: list[dict[str, Any]],
    model_path: str,
    tokenizer: Any,
    *,
    seq_len: int,
    max_new_tokens: int = 512,
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    """Replace assistant replies with native BF16 model self-generated responses."""
    from transformers import AutoModelForCausalLM

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map=None
    ).to(device)
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    prompts: list[tuple[int, str, list[dict[str, Any]], list[dict[str, Any]] | None]] = []
    for idx, rec in enumerate(records):
        msgs = rec.get("messages")
        tools = rec.get("tools")
        if not isinstance(msgs, list) or not msgs:
            continue
        # Keep prefix up to the first user message so BF16 generates its own <think> / <tool_call> / reply.
        prefix: list[dict[str, Any]] = []
        for m in msgs:
            prefix.append(m)
            if m.get("role") == "user":
                break
        if not prefix or prefix[-1].get("role") != "user":
            continue
        try:
            kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if tools:
                kwargs["tools"] = tools
            prompt_str = str(tokenizer.apply_chat_template(prefix, **kwargs))
        except Exception:
            prompt_str = str(tokenizer.apply_chat_template(prefix, tokenize=False, add_generation_prompt=True))
        # Trim over-long prompts so prompt + generation fits seq_len comfortably.
        prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        if len(prompt_ids) > seq_len - 192:
            prompt_str = tokenizer.decode(prompt_ids[: seq_len - 192], skip_special_tokens=False)
        prompts.append((idx, prompt_str, prefix, tools))

    updated = [dict(r) for r in records]
    for b0 in range(0, len(prompts), batch_size):
        chunk = prompts[b0 : b0 + batch_size]
        enc = tokenizer([c[1] for c in chunk], return_tensors="pt", padding=True).to(device)
        in_len = int(enc["input_ids"].shape[1])
        with torch.no_grad():
            gen_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        for row_i, (rec_idx, _pstr, prefix, tools) in enumerate(chunk):
            reply = tokenizer.decode(gen_ids[row_i, in_len:], skip_special_tokens=True).strip()
            new_msgs = list(prefix) + [{"role": "assistant", "content": reply}]
            rendered = render_record({"messages": new_msgs, "tools": tools}, tokenizer)
            if rendered:
                ids = tokenizer.encode(rendered, add_special_tokens=False)
                if len(ids) >= seq_len:
                    updated[rec_idx]["text"] = rendered
                    updated[rec_idx]["input_ids"] = ids[:seq_len]
                    updated[rec_idx]["orig_tokens"] = len(ids)
                    updated[rec_idx]["self_calibrated"] = True
                elif len(ids) >= max(128, seq_len // 2):
                    # Append original suffix tokens only if self-gen was shorter than seq_len, keeping zero padding.
                    pad_tail = updated[rec_idx]["input_ids"]
                    merged = (ids + [tokenizer.eos_token_id] + pad_tail)[:seq_len]
                    updated[rec_idx]["text"] = rendered
                    updated[rec_idx]["input_ids"] = merged
                    updated[rec_idx]["orig_tokens"] = len(ids)
                    updated[rec_idx]["self_calibrated"] = True

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return updated


def build_chat_agent_calibration(
    model_path: str,
    out_prefix: Path,
    *,
    sources: tuple[DomainSource, ...] = DEFAULT_CHAT_AGENT_SOURCES,
    total_samples: int = 512,
    seq_len: int = 1024,
    min_tokens: int = 256,
    seed: int = 42,
    self_calibrate: bool = False,
    self_calib_max_new_tokens: int = 512,
    self_calib_batch_size: int = 8,
) -> dict[str, Any]:
    """Fetch, template-render, length-filter, shuffle, and save a multi-domain Chat+Coding-Agent calibration set."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    eos_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)

    # Scale quotas proportionally if total_samples != sum(source quotas)
    base_total = sum(s.quota for s in sources)
    quotas: dict[str, int] = {}
    allocated = 0
    for i, src in enumerate(sources):
        if i + 1 == len(sources):
            q = max(1, total_samples - allocated)
        else:
            q = max(1, round(src.quota * total_samples / base_total))
            allocated += q
        quotas[src.domain] = q

    candidates: dict[str, list[dict[str, Any]]] = {}
    for src in sources:
        q = quotas[src.domain]
        fetch_n = max(q + 32, int(q * src.fetch_factor))
        print(f"[calib] Fetching {src.domain} from {src.repo} [{src.config}/{src.split}] (need {q}, fetch {fetch_n})...")
        rows = fetch_hf_rows(src.repo, src.config, src.split, offset=src.offset, count=fetch_n)
        pool: list[dict[str, Any]] = []
        for row in rows:
            if src.filter_field and str(row.get(src.filter_field, "")).lower() != str(src.filter_value).lower():
                continue
            msgs, tools, _ = normalize_record(row)
            rendered = render_record(row, tokenizer)
            if not rendered or len(rendered.strip()) < 200:
                continue
            ids = tokenizer.encode(rendered, add_special_tokens=False)
            if len(ids) < min_tokens:
                continue
            pool.append(
                {
                    "domain": src.domain,
                    "source": f"{src.repo}:{src.config}/{src.split}",
                    "text": rendered,
                    "input_ids": ids,
                    "messages": msgs,
                    "tools": tools,
                }
            )
        candidates[src.domain] = pool
        n_long = sum(1 for x in pool if len(x["input_ids"]) >= seq_len)
        print(f"        kept {len(pool)} >= {min_tokens} tok ({n_long} >= {seq_len} tok)")

    selected, tensor = select_and_shuffle_sequences(
        candidates,
        quotas,
        seq_len=seq_len,
        min_tokens=min_tokens,
        seed=seed,
        eos_token_id=eos_id,
    )

    if self_calibrate:
        print(f"[calib] Running BF16 self-calibration on {len(selected)} samples...")
        selected = _self_calibrate_records(
            selected,
            model_path,
            tokenizer,
            seq_len=seq_len,
            max_new_tokens=self_calib_max_new_tokens,
            batch_size=self_calib_batch_size,
        )
        tensor = torch.tensor([x["input_ids"] for x in selected], dtype=torch.long)

    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    pt_path = out_prefix.with_suffix(".pt")
    jsonl_path = out_prefix.with_suffix(".jsonl")
    meta_path = out_prefix.with_name(f"{out_prefix.name}.meta.json")

    torch.save(tensor, pt_path)
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for item in selected:
            rec = {
                "domain": item["domain"],
                "source": item["source"],
                "orig_tokens": item["orig_tokens"],
                "packed": bool(item.get("packed", False)),
                "self_calibrated": bool(item.get("self_calibrated", False)),
                "text": item["text"],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = _compute_stats(selected, seq_len)
    stats["model_path"] = model_path
    stats["seed"] = seed
    stats["self_calibrated"] = self_calibrate
    stats["pt_path"] = str(pt_path)
    stats["jsonl_path"] = str(jsonl_path)
    meta_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[calib] Saved {tuple(tensor.shape)} -> {pt_path} & {jsonl_path}")
    return stats


def load_calibration_config(config_path: Path) -> dict[str, Any]:
    """Load calibration builder settings (paths, quotas, optional custom sources) from YAML."""
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Calibration config must be a YAML mapping: {config_path}")
    return raw


def _parse_sources_from_config(raw_sources: Any) -> tuple[DomainSource, ...] | None:
    if raw_sources is None:
        return None
    if not isinstance(raw_sources, list):
        raise ValueError("Calibration config 'sources' must be a list of source mappings")
    parsed: list[DomainSource] = []
    for item in raw_sources:
        if not isinstance(item, dict):
            raise ValueError("Each entry in 'sources' must be a mapping")
        parsed.append(DomainSource(**item))
    return tuple(parsed)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build multi-domain Chat + Coding Agent PTQ calibration dataset")
    parser.add_argument("--config", default=None, help="Optional YAML config providing model_path, out_prefix, and options")
    parser.add_argument("--model", default=None, help="Target HF model directory (overrides config.model_path)")
    parser.add_argument("--out-prefix", default=None, help="Output file prefix (overrides config.out_prefix)")
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--min-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--self-calibrate", action="store_true", default=None)
    parser.add_argument("--self-calib-max-new-tokens", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = load_calibration_config(Path(args.config)) if args.config else {}
    model_path = args.model or cfg.get("model_path") or cfg.get("model")
    out_prefix = args.out_prefix or cfg.get("out_prefix")
    if not model_path or not out_prefix:
        parser.error("Must provide --model and --out-prefix either via CLI flags or --config YAML")

    sources = _parse_sources_from_config(cfg.get("sources")) or DEFAULT_CHAT_AGENT_SOURCES
    build_chat_agent_calibration(
        model_path=str(model_path),
        out_prefix=Path(str(out_prefix)),
        sources=sources,
        total_samples=int(args.samples if args.samples is not None else cfg.get("samples", 512)),
        seq_len=int(args.seq_len if args.seq_len is not None else cfg.get("seq_len", 1024)),
        min_tokens=int(args.min_tokens if args.min_tokens is not None else cfg.get("min_tokens", 256)),
        seed=int(args.seed if args.seed is not None else cfg.get("seed", 42)),
        self_calibrate=bool(args.self_calibrate if args.self_calibrate is not None else cfg.get("self_calibrate", False)),
        self_calib_max_new_tokens=int(
            args.self_calib_max_new_tokens
            if args.self_calib_max_new_tokens is not None
            else cfg.get("self_calib_max_new_tokens", 512)
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
