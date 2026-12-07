from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors import safe_open
from safetensors.torch import save_file

from quantools.export import validate_checkpoint
from quantools.schema.recipe import load_recipe, save_recipe, TransformConfig


def _clone_and_perturb_tiny_moe(src_dir: Path, dst_dir: Path) -> Path:
    """Copy TinyMoE checkpoint and inject an outlier lm_head + noisy layer 2 for E2E Way A diagnostics."""
    shutil.copytree(src_dir, dst_dir)
    index_path = dst_dir / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]

    by_shard: dict[str, list[str]] = {}
    for key, shard in weight_map.items():
        if key == "lm_head.weight" or key.startswith("model.layers.2."):
            by_shard.setdefault(shard, []).append(key)

    gen = torch.Generator().manual_seed(2026)
    for shard_name, keys_to_edit in by_shard.items():
        shard_path = dst_dir / shard_name
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k)

        for k in keys_to_edit:
            if k == "lm_head.weight":
                w = tensors[k].to(torch.float32).clone()
                w[:, 0] = w[:, 0] * 50.0 + 2.5
                tensors[k] = w.to(torch.bfloat16)
            elif k.startswith("model.layers.2.") and k.endswith(".weight") and tensors[k].ndim == 2:
                if ".mlp.gate." in k:
                    continue
                w = tensors[k].to(torch.float32).clone()
                rows, cols = w.shape
                spikes = (torch.rand((rows, cols), generator=gen) < 0.04).to(torch.float32)
                signs = torch.where(torch.rand((rows, cols), generator=gen) < 0.5, -1.0, 1.0)
                w = w + spikes * signs * 0.45
                tensors[k] = w.to(torch.bfloat16)

        save_file(tensors, shard_path)
    return dst_dir


def test_cli_full_way_a_flow_diagnose_quantize_validate_feedback_hotswap(
    tiny_moe_bf16_dir: Path,
    tmp_path: Path,
) -> None:
    from quantools.cli import main

    model_dir = _clone_and_perturb_tiny_moe(tiny_moe_bf16_dir, tmp_path / "perturbed_moe")
    run_dir = tmp_path / "runs" / "way_a"

    # 1. quantools diagnose -> creates recipe.yaml, metrics.json, profiler.json, report.html, 4 PNGs
    rc_diag = main(
        [
            "diagnose",
            "--model",
            str(model_dir),
            "--base-scheme",
            "w4a8_kv8_head",
            "--calib-data",
            "synthetic",
            "--out",
            str(run_dir),
            "--storage",
            "shared_posix",
            "--top-k-e2e",
            "3",
        ]
    )
    assert rc_diag == 0

    recipe_path = run_dir / "recipe.yaml"
    metrics_path = run_dir / "metrics.json"
    profiler_path = run_dir / "profiler.json"
    report_html = run_dir / "report.html"
    expected_pngs = [
        run_dir / "chart1_layer_sensitivity.png",
        run_dir / "chart2_component_heatmap.png",
        run_dir / "chart3_accuracy_before_after.png",
        run_dir / "chart4_perf_bottleneck.png",
    ]
    assert recipe_path.is_file()
    assert metrics_path.is_file()
    assert profiler_path.is_file()
    assert report_html.is_file()
    for png in expected_pngs:
        assert png.is_file() and png.stat().st_size > 5_000

    recipe_text = recipe_path.read_text(encoding="utf-8")
    assert "#" in recipe_text
    loaded_recipe = load_recipe(recipe_path)
    assert len(loaded_recipe.overrides) >= 1

    # 2. quantools quantize -> exports compressed-tensors checkpoint with shards/ + config.json + index
    rc_quant = main(["quantize", "--recipe", str(recipe_path)])
    assert rc_quant == 0

    output_dir = Path(loaded_recipe.output_dir)
    assert (output_dir / "shards").is_dir()
    assert (output_dir / "config.json").is_file()
    assert (output_dir / "model.safetensors.index.json").is_file()
    assert (output_dir / "quantools_manifest.json").is_file()
    assert (output_dir / "shards" / "passthrough.safetensors").is_file()

    # 3. quantools validate -> exits 0 (also check console entry point script)
    assert main(["validate", "--checkpoint", str(output_dir)]) == 0
    quantools_bin = Path(sys.executable).parent / "quantools"
    if quantools_bin.exists():
        proc = subprocess.run(
            [str(quantools_bin), "validate", "--checkpoint", str(output_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    # Corrupt checkpoint check -> validate must exit 1
    bad_ckpt = tmp_path / "bad_ckpt"
    bad_ckpt.mkdir()
    assert main(["validate", "--checkpoint", str(bad_ckpt)]) == 1

    # 4. Write failing eval_results.json (gsm8k drop 0.04 > 0.015), run quantools feedback --auto-patch
    eval_path = tmp_path / "eval_results.json"
    eval_path.write_text(
        json.dumps({"baseline": {"gsm8k": 0.89}, "quantized": {"gsm8k": 0.85}}),
        encoding="utf-8",
    )

    shard_files = {p.name: p for p in (output_dir / "shards").glob("unit_*.safetensors")}
    pt_shard = output_dir / "shards" / "passthrough.safetensors"
    mtimes_before = {name: p.stat().st_mtime_ns for name, p in shard_files.items()}
    pt_mtime_before = pt_shard.stat().st_mtime_ns
    chart3_mtime_before = (run_dir / "chart3_accuracy_before_after.png").stat().st_mtime_ns

    time.sleep(0.03)
    rc_fb = main(
        [
            "feedback",
            "--run-dir",
            str(run_dir),
            "--eval-results",
            str(eval_path),
            "--auto-patch",
        ]
    )
    assert rc_fb == 0

    round1_recipe_path = run_dir / "recipe_round1.yaml"
    assert round1_recipe_path.is_file()
    round1_recipe = load_recipe(round1_recipe_path)
    patched_units = {
        rule.pattern
        for rule in round1_recipe.overrides
        if rule.reason and "Round" in rule.reason
    }
    assert len(patched_units) >= 1

    mtimes_after = {name: p.stat().st_mtime_ns for name, p in shard_files.items()}
    changed_shards = [n for n in shard_files if mtimes_after[n] > mtimes_before[n]]
    untouched_shards = [n for n in shard_files if mtimes_after[n] == mtimes_before[n]]
    assert len(changed_shards) == len(patched_units)
    assert len(untouched_shards) >= 1
    assert pt_shard.stat().st_mtime_ns == pt_mtime_before
    assert (run_dir / "chart3_accuracy_before_after.png").stat().st_mtime_ns > chart3_mtime_before
    assert main(["validate", "--checkpoint", str(output_dir)]) == 0

    # Stage-0 R1 change on partial --layers hot-swap must be rejected (non-zero exit)
    bad_r1_recipe = round1_recipe.model_copy(
        update={
            "stage0_transform": TransformConfig(
                method="hadamard", scope="stage0_global", block_size=32, seed=99, mode="offline_only"
            )
        }
    )
    bad_r1_path = tmp_path / "bad_r1_recipe.yaml"
    save_recipe(bad_r1_recipe, bad_r1_path)
    assert main(["quantize", "--recipe", str(bad_r1_path), "--layers", "model.layers.1"]) != 0


def test_cli_block_fp8_and_native_fp4_inputs_with_run_auto(
    tiny_moe_fp8_dir: Path,
    tiny_moe_fp4_dir: Path,
    tmp_path: Path,
) -> None:
    from quantools.cli import main

    # 1. Block-FP8 input with ignore_mode=preserve_source & passthrough_mtp=copy
    fp8_run_dir = tmp_path / "run_fp8"
    fp8_cfg_path = tmp_path / "fp8_auto.yaml"
    fp8_cfg_path.write_text(
        "\n".join(
            [
                "base_scheme: w4a8_kv8_head",
                "storage: shared_posix",
                "passthrough_mtp: copy",
                "ignore_mode: preserve_source",
                "calib_data: synthetic",
                f"output_dir: {fp8_run_dir / 'output'}",
                "overrides:",
                "  - pattern: '*self_attn.q_proj*'",
                "    scheme:",
                "      ignore: true",
                "    ignore_mode: preserve_source",
                "    reason: 'Keep Block-FP8 q_proj in source precision'",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rc_fp8 = main(
        [
            "run",
            "--auto",
            "--model",
            str(tiny_moe_fp8_dir),
            "--config",
            str(fp8_cfg_path),
        ]
    )
    assert rc_fp8 == 0
    fp8_out = fp8_run_dir / "output"
    assert validate_checkpoint(fp8_out).ok is True
    assert (fp8_run_dir / "profiler.json").is_file() or (fp8_out / "profiler.json").is_file()

    # Verify MTP tensors passthrough-copied untouched & ignored q_proj preserved as FP8
    fp8_index = json.loads((fp8_out / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert "model.layers.4.eh_proj.weight" in fp8_index["weight_map"]
    src_fp8_index = json.loads((tiny_moe_fp8_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    src_eh_shard = tiny_moe_fp8_dir / src_fp8_index["weight_map"]["model.layers.4.eh_proj.weight"]
    out_eh_shard = fp8_out / fp8_index["weight_map"]["model.layers.4.eh_proj.weight"]
    with safe_open(src_eh_shard, framework="pt", device="cpu") as f_src, safe_open(
        out_eh_shard, framework="pt", device="cpu"
    ) as f_out:
        assert torch.equal(
            f_src.get_tensor("model.layers.4.eh_proj.weight"),
            f_out.get_tensor("model.layers.4.eh_proj.weight"),
        )

    out_l0_shard = fp8_out / fp8_index["weight_map"]["model.layers.0.self_attn.q_proj.weight"]
    with safe_open(out_l0_shard, framework="pt", device="cpu") as f_l0:
        assert f_l0.get_tensor("model.layers.0.self_attn.q_proj.weight").dtype == torch.float8_e4m3fn
        assert "model.layers.0.self_attn.q_proj.weight_scale_inv" in f_l0.keys()

    # 2. Native FP4 input with ignore_mode=upcast_bf16 & passthrough_mtp=copy + local JSONL calib
    jsonl_path = tmp_path / "calib.jsonl"
    jsonl_path.write_text(
        json.dumps({"text": "Hello quantized MoE world"}) + "\n" + json.dumps({"input_ids": [1, 5, 9, 13, 17, 21]}) + "\n",
        encoding="utf-8",
    )
    fp4_run_dir = tmp_path / "run_fp4"
    fp4_cfg_path = tmp_path / "fp4_auto.yaml"
    fp4_cfg_path.write_text(
        "\n".join(
            [
                "base_scheme: w4a16",
                "storage: rank0_scatter_gather",
                "passthrough_mtp: copy",
                "ignore_mode: upcast_bf16",
                f"calib_data: {jsonl_path}",
                f"output_dir: {fp4_run_dir / 'output'}",
                "overrides:",
                "  - pattern: '*self_attn.q_proj*'",
                "    scheme:",
                "      ignore: true",
                "    ignore_mode: upcast_bf16",
                "    reason: 'Upcast ignored FP4 q_proj to BF16'",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rc_fp4 = main(
        [
            "run",
            "--auto",
            "--model",
            str(tiny_moe_fp4_dir),
            "--config",
            str(fp4_cfg_path),
        ]
    )
    assert rc_fp4 == 0
    fp4_out = fp4_run_dir / "output"
    assert validate_checkpoint(fp4_out).ok is True
    assert (fp4_run_dir / "profiler.json").is_file() or (fp4_out / "profiler.json").is_file()

    from quantools.io.decoder import DecoderRegistry
    from quantools.io.loader import LazyShardLoader
    from quantools.topology.adapter import parse_topology

    topo_fp4 = parse_topology(tiny_moe_fp4_dir)
    ref_loader = LazyShardLoader(tiny_moe_fp4_dir, topo_fp4, DecoderRegistry())
    ref_q_w = ref_loader.load_unit_tensors(topo_fp4.units[1], decode=True)["model.layers.0.self_attn.q_proj.weight"]

    fp4_index = json.loads((fp4_out / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert "model.layers.4.eh_proj.weight" in fp4_index["weight_map"]
    out_fp4_l0 = fp4_out / fp4_index["weight_map"]["model.layers.0.self_attn.q_proj.weight"]
    with safe_open(out_fp4_l0, framework="pt", device="cpu") as f_fp4_l0:
        exported_q_w = f_fp4_l0.get_tensor("model.layers.0.self_attn.q_proj.weight")
        assert exported_q_w.dtype == torch.bfloat16
        assert "model.layers.0.self_attn.q_proj.weight_scale" not in f_fp4_l0.keys()
        assert torch.allclose(exported_q_w.float(), ref_q_w.float(), atol=1e-4, rtol=1e-4)


def test_cli_run_auto_with_eval_cmd_closed_loop_and_error_handling(
    tiny_moe_bf16_dir: Path,
    tmp_path: Path,
) -> None:
    from quantools.cli import main

    model_dir = _clone_and_perturb_tiny_moe(tiny_moe_bf16_dir, tmp_path / "perturbed_loop")
    run_dir = tmp_path / "run_loop"
    cfg_path = tmp_path / "loop_cfg.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "base_scheme: w4a8_kv8_head",
                "storage: shared_posix",
                "calib_data: synthetic",
                f"output_dir: {run_dir / 'output'}",
                "eval_gate:",
                "  max_drop: 0.015",
                "  metrics: [gsm8k]",
                "  top_n_patch: 2",
                "  max_fallback_rounds: 3",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Mock engine eval script: fails on round 0 (drop=0.04), passes once feedback patches round >= 1.
    eval_script = tmp_path / "mock_eval.py"
    eval_script.write_text(
        "\n".join(
            [
                "import json, sys",
                "from pathlib import Path",
                "ckpt_dir, out_json, rnd = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])",
                "assert (ckpt_dir / 'config.json').is_file()",
                "score = 0.85 if rnd == 0 else 0.885",
                "out_json.write_text(json.dumps({'baseline': {'gsm8k': 0.89}, 'quantized': {'gsm8k': score}}))",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    eval_cmd = f"{sys.executable} {eval_script} {{output_dir}} {{eval_out}} {{round}}"
    rc = main(
        [
            "run",
            "--auto",
            "--model",
            str(model_dir),
            "--config",
            str(cfg_path),
            "--eval-cmd",
            eval_cmd,
        ]
    )
    assert rc == 0
    assert (run_dir / "recipe_round1.yaml").is_file()
    assert not (run_dir / "recipe_round2.yaml").is_file()
    assert validate_checkpoint(run_dir / "output").ok is True
    assert (run_dir / "after_metrics.json").is_file()
    assert (run_dir / "decisions.json").is_file()
    report_html = (run_dir / "report.html").read_text(encoding="utf-8")
    assert "After SQNR" in report_html
    assert "eval_drop_fallback" in report_html
    assert "No anomalies flagged above thresholds." not in report_html

    # Actionable error on unknown preset / missing datasets package (exit 1 on CLI, ImportError/ValueError on helpers)
    assert (
        main(
            [
                "diagnose",
                "--model",
                str(model_dir),
                "--base-scheme",
                "nonexistent_scheme_xyz",
                "--out",
                str(tmp_path / "bad_diag"),
            ]
        )
        == 1
    )

    from quantools.cli import load_calibration_tokens, resolve_base_scheme

    with pytest.raises(ValueError, match="Unknown --base-scheme"):
        resolve_base_scheme("nonexistent_scheme_xyz")

    pt_calib = tmp_path / "calib.pt"
    torch.save(torch.tensor([[1, 2, 3, 4]], dtype=torch.long), pt_calib)
    loaded_pt = load_calibration_tokens(str(pt_calib), model_dir)
    assert loaded_pt.shape == (1, 4) and loaded_pt.dtype == torch.long

    import builtins
    real_import = builtins.__import__

    def _no_datasets(name: str, *args: object, **kwargs: object) -> object:
        if name == "datasets":
            raise ImportError("No module named 'datasets'")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    old_import = builtins.__import__
    builtins.__import__ = _no_datasets  # type: ignore[assignment]
    try:
        with pytest.raises(ImportError, match="datasets"):
            load_calibration_tokens("ultrachat", model_dir)
    finally:
        builtins.__import__ = old_import


def test_cli_tied_dense_and_cascade_downstream_and_mtp_drop(
    tiny_dense_tied_dir: Path,
    tiny_moe_bf16_dir: Path,
    tmp_path: Path,
) -> None:
    from quantools.cli import main

    # 1. Tied dense model with Stage-0 R1 + --base-scheme YAML file
    scheme_yaml = tmp_path / "dense_scheme.yaml"
    scheme_yaml.write_text(
        "\n".join(
            [
                "base_scheme: w4a8_kv8_head",
                "storage: shared_posix",
                "stage0_transform:",
                "  type: rotation",
                "  method: hadamard",
                "  scope: stage0_global",
                "  block_size: 32",
                "  mode: offline_only",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tied_run = tmp_path / "tied_run"
    assert (
        main(
            [
                "diagnose",
                "--model",
                str(tiny_dense_tied_dir),
                "--base-scheme",
                str(scheme_yaml),
                "--calib-data",
                "synthetic",
                "--out",
                str(tied_run),
                "--top-k-e2e",
                "2",
            ]
        )
        == 0
    )
    assert main(["quantize", "--recipe", str(tied_run / "recipe.yaml")]) == 0
    tied_recipe = load_recipe(tied_run / "recipe.yaml")
    assert validate_checkpoint(Path(tied_recipe.output_dir)).ok is True

    # 2. passthrough_mtp: drop + --layers --cascade-downstream
    drop_run = tmp_path / "drop_run"
    assert (
        main(
            [
                "diagnose",
                "--model",
                str(tiny_moe_bf16_dir),
                "--base-scheme",
                "w4a16",
                "--calib-data",
                "synthetic",
                "--out",
                str(drop_run),
                "--passthrough-mtp",
                "drop",
                "--storage",
                "shared_posix",
            ]
        )
        == 0
    )
    drop_recipe_path = drop_run / "recipe.yaml"
    assert main(["quantize", "--recipe", str(drop_recipe_path)]) == 0
    drop_out = Path(load_recipe(drop_recipe_path).output_dir)
    assert not (drop_out / "shards" / "passthrough.safetensors").exists()
    drop_index = json.loads((drop_out / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert not any(k.startswith("model.layers.4.") for k in drop_index["weight_map"])

    # Cascade downstream from model.layers.2 -> layers 0,1 stay untouched; layers 2,3,norm,lm_head update
    shard_mtimes_before = {
        p.name: p.stat().st_mtime_ns for p in (drop_out / "shards").glob("unit_*.safetensors")
    }
    time.sleep(0.03)
    assert (
        main(
            [
                "quantize",
                "--recipe",
                str(drop_recipe_path),
                "--layers",
                "model.layers.2",
                "--cascade-downstream",
            ]
        )
        == 0
    )
    shard_mtimes_after = {
        p.name: p.stat().st_mtime_ns for p in (drop_out / "shards").glob("unit_*.safetensors")
    }
    assert shard_mtimes_after["unit_model.layers.0.safetensors"] == shard_mtimes_before["unit_model.layers.0.safetensors"]
    assert shard_mtimes_after["unit_model.layers.1.safetensors"] == shard_mtimes_before["unit_model.layers.1.safetensors"]
    assert shard_mtimes_after["unit_model.layers.2.safetensors"] > shard_mtimes_before["unit_model.layers.2.safetensors"]
    assert shard_mtimes_after["unit_model.layers.3.safetensors"] > shard_mtimes_before["unit_model.layers.3.safetensors"]
    assert main(["validate", "--checkpoint", str(drop_out)]) == 0


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _dist_cli_worker(rank: int, world_size: int, port: int, model_dir_str: str, cfg_path_str: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        from quantools.cli import main

        rc = main(["run", "--auto", "--model", model_dir_str, "--config", cfg_path_str])
        assert rc == 0
    finally:
        dist.destroy_process_group()


def test_cli_distributed_2rank_rank0_scatter_gather_run_auto(
    tiny_moe_bf16_dir: Path,
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "dist_run"
    cfg_path = tmp_path / "dist_cfg.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "base_scheme: w4a8_kv8_head",
                "storage: rank0_scatter_gather",
                "calib_data: synthetic",
                "top_k_e2e: 2",
                f"output_dir: {run_dir / 'output'}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    port = _find_free_port()
    mp.spawn(
        _dist_cli_worker,
        args=(2, port, str(tiny_moe_bf16_dir), str(cfg_path)),
        nprocs=2,
        join=True,
    )
    out_dir = run_dir / "output"
    assert validate_checkpoint(out_dir).ok is True
    assert (run_dir / "recipe.yaml").is_file()
    assert (run_dir / "metrics.json").is_file()
    assert (out_dir / "profiler.json").is_file()


def _dist_hotswap_r1_worker(
    rank: int,
    world_size: int,
    port: int,
    bad_recipe_str: str,
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        import quantools.cli as cli_mod
        from quantools.distributed import init_dist_context

        if rank != 0:
            def _forbid_local_manifest(*args: object, **kwargs: object) -> None:
                raise AssertionError("Non-rank-0 must not read manifest from local disk")

            cli_mod.check_hotswap_compatibility = _forbid_local_manifest  # type: ignore[assignment]

        bad_recipe_path = Path(bad_recipe_str)
        recipe = load_recipe(bad_recipe_path)
        dist_ctx = init_dist_context(backend="gloo")
        with pytest.raises(ValueError, match="Stage-0|R1"):
            cli_mod._run_quantize_pipeline(recipe, bad_recipe_path.parent, dist_ctx, layers=["model.layers.1"])

        rc = cli_mod.main(["quantize", "--recipe", str(bad_recipe_path), "--layers", "model.layers.1"])
        assert rc == 1
    finally:
        dist.destroy_process_group()


def test_cli_distributed_2rank_hotswap_rejects_stage0_r1_without_hang(
    tiny_moe_bf16_dir: Path,
    tmp_path: Path,
) -> None:
    from quantools.cli import main

    run_dir = tmp_path / "r1_dist_run"
    cfg_path = tmp_path / "r1_dist_cfg.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "base_scheme: w4a8_kv8_head",
                "storage: rank0_scatter_gather",
                "calib_data: synthetic",
                "top_k_e2e: 2",
                f"output_dir: {run_dir / 'output'}",
                "stage0_transform:",
                "  type: rotation",
                "  method: hadamard",
                "  scope: stage0_global",
                "  block_size: 32",
                "  seed: 7",
                "  mode: offline_only",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert main(["run", "--auto", "--model", str(tiny_moe_bf16_dir), "--config", str(cfg_path)]) == 0

    recipe = load_recipe(run_dir / "recipe.yaml")
    bad_r1_recipe = recipe.model_copy(
        update={
            "stage0_transform": TransformConfig(
                method="hadamard", scope="stage0_global", block_size=32, seed=99, mode="offline_only"
            )
        }
    )
    bad_recipe_path = run_dir / "bad_r1_recipe.yaml"
    save_recipe(bad_r1_recipe, bad_recipe_path)

    port = _find_free_port()
    mp.spawn(
        _dist_hotswap_r1_worker,
        args=(2, port, str(bad_recipe_path)),
        nprocs=2,
        join=True,
    )


def _dist_pp_fp8_worker(rank: int, world_size: int, port: int, recipe_path_str: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        from quantools.cli import main

        rc = main(["quantize", "--recipe", recipe_path_str])
        assert rc == 0
    finally:
        dist.destroy_process_group()


def test_cli_distributed_2rank_pp_rank0_scatter_gather_preserves_fp8_on_rank1(
    tiny_moe_fp8_dir: Path,
    tmp_path: Path,
) -> None:
    from quantools.schema.recipe import OverrideRule, QuantScheme, Recipe

    out_dir = tmp_path / "pp_fp8_out"
    recipe_path = tmp_path / "pp_fp8_recipe.yaml"
    recipe = Recipe(
        model_path=str(tiny_moe_fp8_dir),
        output_dir=str(out_dir),
        storage="rank0_scatter_gather",
        forward_mode="pp",
        passthrough_mtp="copy",
        ignore_mode="preserve_source",
        defaults=QuantScheme(w_bits=4, w_type="int", w_symmetric=True, w_strategy="group", group_size=128),
        overrides=[
            OverrideRule(pattern="*embed_tokens*", scheme=QuantScheme(ignore=True)),
            # model.layers.3 sits on stage 1 (rank 1) under 2-rank partition_layers over 7 units.
            OverrideRule(
                pattern="model.layers.3.self_attn.q_proj",
                scheme=QuantScheme(ignore=True),
                ignore_mode="preserve_source",
            ),
        ],
    )
    save_recipe(recipe, recipe_path)

    port = _find_free_port()
    mp.spawn(
        _dist_pp_fp8_worker,
        args=(2, port, str(recipe_path)),
        nprocs=2,
        join=True,
    )

    assert validate_checkpoint(out_dir).ok is True
    out_index = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    src_index = json.loads((tiny_moe_fp8_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))

    q_key = "model.layers.3.self_attn.q_proj.weight"
    s_key = "model.layers.3.self_attn.q_proj.weight_scale_inv"
    assert s_key in out_index["weight_map"]
    with safe_open(out_dir / out_index["weight_map"][q_key], framework="pt", device="cpu") as f_out, safe_open(
        tiny_moe_fp8_dir / src_index["weight_map"][q_key], framework="pt", device="cpu"
    ) as f_src:
        out_q = f_out.get_tensor(q_key)
        src_q = f_src.get_tensor(q_key)
        assert out_q.dtype == torch.float8_e4m3fn
        assert torch.equal(out_q.view(torch.uint8), src_q.view(torch.uint8))
        assert s_key in f_out.keys()
        assert torch.equal(f_out.get_tensor(s_key), f_src.get_tensor(s_key))


def test_cli_moe_real_router_indices_and_mixed_backend_within_unit(
    tiny_moe_bf16_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types
    import quantools.cli as cli_mod
    from quantools.schema.recipe import KVCacheConfig, OverrideRule, QuantScheme, Recipe

    # Clone tiny_moe_bf16 and deterministically route all tokens in layer 0 away from experts 2 and 3.
    model_dir = tmp_path / "skewed_router_moe"
    shutil.copytree(tiny_moe_bf16_dir, model_dir)
    idx_data = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    for shard_name in set(idx_data["weight_map"].values()):
        sp = model_dir / shard_name
        td: dict[str, torch.Tensor] = {}
        with safe_open(sp, framework="pt", device="cpu") as f:
            for k in f.keys():
                td[k] = f.get_tensor(k)
        changed = False
        if "model.embed_tokens.weight" in td:
            emb = td["model.embed_tokens.weight"].clone()
            emb[:, 0] = 50.0
            td["model.embed_tokens.weight"] = emb
            changed = True
        if "model.layers.0.mlp.gate.weight" in td:
            w = torch.zeros_like(td["model.layers.0.mlp.gate.weight"], dtype=torch.float32)
            w[:, 0] = torch.tensor([10.0, 8.0, -50.0, -50.0], dtype=torch.float32)
            td["model.layers.0.mlp.gate.weight"] = w.to(torch.bfloat16)
            changed = True
        if changed:
            save_file(td, sp)

    # Install mock llmcompressor and auto_round to test Important #5 mixed-backend splitting within model.layers.0
    lc_calls: list[str] = []
    ar_calls: list[str] = []
    lc_root = types.ModuleType("llmcompressor")
    lc_mods = types.ModuleType("llmcompressor.modifiers")
    lc_q = types.ModuleType("llmcompressor.modifiers.quantization")

    class _MockGPTQ:
        def __init__(self, **kwargs: object) -> None:
            pass

        def quantize_module(self, module: torch.nn.Module, inputs: torch.Tensor | None = None) -> None:
            lc_calls.append(getattr(module, "module_name", ""))
            if inputs is not None:
                _ = module(inputs)

    lc_q.QuantizationModifier = _MockGPTQ  # type: ignore[attr-defined]
    lc_q.GPTQModifier = _MockGPTQ  # type: ignore[attr-defined]
    lc_mods.quantization = lc_q  # type: ignore[attr-defined]
    lc_root.modifiers = lc_mods  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "llmcompressor", lc_root)
    monkeypatch.setitem(sys.modules, "llmcompressor.modifiers", lc_mods)
    monkeypatch.setitem(sys.modules, "llmcompressor.modifiers.quantization", lc_q)

    ar_pkg = types.ModuleType("auto_round")

    class _MockAR:
        def __init__(self, model: torch.nn.Module, **kwargs: object) -> None:
            self.model = model
            self.dl = kwargs.get("dataloader") or []
            for name, _ in model.named_modules():
                if name:
                    ar_calls.append(name)

        def quantize(self) -> tuple[torch.nn.Module, dict]:
            with torch.no_grad():
                for b in self.dl:
                    self.model(b)
            return self.model, {}

    ar_pkg.AutoRound = _MockAR  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "auto_round", ar_pkg)

    # Spy on _run_unit_forward to verify terminal lm_head forward is skipped in quantize (Important #6)
    fwd_units: list[str] = []
    orig_run_fwd = cli_mod._run_unit_forward

    def _spy_run_fwd(unit, *args, **kwargs):
        fwd_units.append(unit.name)
        return orig_run_fwd(unit, *args, **kwargs)

    monkeypatch.setattr(cli_mod, "_run_unit_forward", _spy_run_fwd)

    out_dir = tmp_path / "mixed_moe_out"
    recipe_path = tmp_path / "mixed_moe_recipe.yaml"
    recipe = Recipe(
        model_path=str(model_dir),
        output_dir=str(out_dir),
        storage="shared_posix",
        calib_data="synthetic",
        calib_samples=4,
        defaults=QuantScheme(
            backend="native_rtn",
            w_bits=8,
            w_type="int",
            w_strategy="channel",
            a_bits=8,
            a_type="int",
            a_dynamic=False,
            a_strategy="tensor",
        ),
        kv_cache=KVCacheConfig(bits=8, type="float", float_dtype="fp8_e4m3", strategy="head"),
        overrides=[
            OverrideRule(pattern="*embed_tokens*", scheme=QuantScheme(ignore=True)),
            OverrideRule(
                pattern="model.layers.0",
                transform=TransformConfig(method="hadamard", scope="unit_local", block_size=32, mode="auto_fuse_or_online"),
            ),
            OverrideRule(
                pattern="model.layers.0.self_attn.o_proj",
                scheme=QuantScheme(backend="llm_compressor", algorithm="gptq", w_bits=4, group_size=32),
            ),
            OverrideRule(
                pattern="model.layers.0.mlp.shared_experts.down_proj",
                scheme=QuantScheme(backend="auto_round", algorithm="autoround", w_bits=4, group_size=32),
            ),
        ],
    )
    save_recipe(recipe, recipe_path)
    assert cli_mod.main(["quantize", "--recipe", str(recipe_path)]) == 0
    assert validate_checkpoint(out_dir).ok is True

    # Terminal lm_head forward was skipped in quantize
    assert "lm_head" not in fwd_units
    # Mixed backends within model.layers.0 ran properly AND preserved R2/R4 & KV calibration
    assert "model.layers.0.self_attn.o_proj" in lc_calls
    assert any("down_proj" in nm for nm in ar_calls)

    manifest = json.loads((out_dir / "quantools_manifest.json").read_text(encoding="utf-8"))
    assert any("expert 2" in w.lower() for w in manifest["warnings"]), manifest["warnings"]
    assert any("expert 3" in w.lower() for w in manifest["warnings"]), manifest["warnings"]
    assert any(r.get("role") == "R2" for r in manifest["fused_transforms"])
    assert any(t.get("role") == "R4" and "shared_experts.down_proj" in str(t.get("target")) for t in manifest["online_transforms"])
    assert "model.layers.0.self_attn.k_scale" in json.loads((out_dir / "model.safetensors.index.json").read_text())["weight_map"]


def test_cli_stage0_r1_non_unit_final_norm_equiv_and_fp8_preserve_rejection(
    tiny_moe_bf16_dir: Path,
    tiny_moe_fp8_dir: Path,
    tiny_dense_tied_dir: Path,
    tmp_path: Path,
) -> None:
    import torch.nn.functional as F
    from quantools.cli import main
    from quantools.schema.recipe import OverrideRule, QuantScheme, Recipe

    # 1. Untied model with non-unit model.norm.weight = linspace(0.5, 2.0, H)
    model_dir = tmp_path / "non_unit_norm_model"
    shutil.copytree(tiny_moe_bf16_dir, model_dir)
    idx_data = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    for shard_name in set(idx_data["weight_map"].values()):
        sp = model_dir / shard_name
        td: dict[str, torch.Tensor] = {}
        with safe_open(sp, framework="pt", device="cpu") as f:
            for k in f.keys():
                td[k] = f.get_tensor(k)
        changed = False
        for k in list(td.keys()):
            if k == "model.norm.weight":
                td[k] = torch.linspace(0.5, 2.0, td[k].shape[0], dtype=torch.bfloat16)
                changed = True
            elif k.endswith(("input_layernorm.weight", "post_attention_layernorm.weight")):
                td[k] = torch.linspace(0.7, 1.5, td[k].shape[0], dtype=torch.bfloat16)
                changed = True
        if changed:
            save_file(td, sp)

    out_dir = tmp_path / "s0_equiv_out"
    recipe_path = tmp_path / "s0_equiv_recipe.yaml"
    recipe = Recipe(
        model_path=str(model_dir),
        output_dir=str(out_dir),
        storage="shared_posix",
        ignore_mode="upcast_bf16",
        stage0_transform=TransformConfig(
            method="quarot", scope="stage0_global", block_size=32, seed=11, mode="offline_only"
        ),
        defaults=QuantScheme(ignore=True),
    )
    save_recipe(recipe, recipe_path)
    assert main(["quantize", "--recipe", str(recipe_path)]) == 0
    assert validate_checkpoint(out_dir).ok is True

    # Load all tensors from source vs Stage-0 rotated exported checkpoint and compare end-to-end logits
    def _load_all(d: Path) -> dict[str, torch.Tensor]:
        wm = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
        out: dict[str, torch.Tensor] = {}
        by_sh: dict[str, list[str]] = {}
        for k, sh in wm.items():
            by_sh.setdefault(sh, []).append(k)
        for sh, ks in by_sh.items():
            with safe_open(d / sh, framework="pt", device="cpu") as f:
                for k in ks:
                    out[k] = f.get_tensor(k).to(torch.float32)
        return out

    def _rmsnorm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w

    def _forward_logits(w: dict[str, torch.Tensor], tokens: torch.Tensor) -> torch.Tensor:
        x = F.embedding(tokens, w["model.embed_tokens.weight"])
        for l_idx in range(4):
            p = f"model.layers.{l_idx}"
            h = _rmsnorm(x, w[f"{p}.input_layernorm.weight"])
            q = F.linear(h, w[f"{p}.self_attn.q_proj.weight"]).view(1, 4, 4, 32).transpose(1, 2)
            k = F.linear(h, w[f"{p}.self_attn.k_proj.weight"]).view(1, 4, 2, 32).transpose(1, 2).repeat_interleave(2, dim=1)
            v = F.linear(h, w[f"{p}.self_attn.v_proj.weight"]).view(1, 4, 2, 32).transpose(1, 2).repeat_interleave(2, dim=1)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(1, 4, 128)
            x = x + F.linear(attn, w[f"{p}.self_attn.o_proj.weight"])
            hm = _rmsnorm(x, w[f"{p}.post_attention_layernorm.weight"])
            sg = F.linear(hm, w[f"{p}.mlp.shared_experts.gate_proj.weight"])
            su = F.linear(hm, w[f"{p}.mlp.shared_experts.up_proj.weight"])
            mlp_out = F.linear(F.silu(sg) * su, w[f"{p}.mlp.shared_experts.down_proj.weight"])
            router_logits = F.linear(hm.reshape(-1, hm.shape[-1]), w[f"{p}.mlp.gate.weight"])
            probs = F.softmax(router_logits, dim=-1)
            vals, idx = torch.topk(probs, k=2, dim=-1)
            vals = vals / vals.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            flat_hm = hm.reshape(-1, hm.shape[-1])
            routed_out = torch.zeros_like(flat_hm)
            for eid in range(4):
                mask = idx == eid
                tok = mask.any(dim=-1).nonzero(as_tuple=False).reshape(-1)
                if tok.numel() == 0:
                    continue
                eg = F.linear(flat_hm[tok], w[f"{p}.mlp.experts.{eid}.gate_proj.weight"])
                eu = F.linear(flat_hm[tok], w[f"{p}.mlp.experts.{eid}.up_proj.weight"])
                ed = F.linear(F.silu(eg) * eu, w[f"{p}.mlp.experts.{eid}.down_proj.weight"])
                w_tok = (vals[tok] * mask[tok].to(torch.float32)).sum(dim=-1, keepdim=True)
                routed_out.index_add_(0, tok, ed * w_tok)
            x = x + mlp_out + routed_out.reshape_as(hm)
        x_fn = _rmsnorm(x, w["model.norm.weight"])
        return F.linear(x_fn, w["lm_head.weight"])

    toks = torch.tensor([[1, 7, 15, 31]], dtype=torch.long)
    w_src = _load_all(model_dir)
    w_rot = _load_all(out_dir)
    assert torch.allclose(w_rot["model.norm.weight"], torch.ones_like(w_rot["model.norm.weight"]))
    logits_fp = _forward_logits(w_src, toks)
    logits_rot = _forward_logits(w_rot, toks)
    assert torch.allclose(logits_rot, logits_fp, atol=2e-2, rtol=2e-2)

    # 2. Stage-0 R1 + preserve_source on block_fp8 module must fail fast with exit code 1 (ValueError)
    bad_fp8_recipe = tmp_path / "bad_s0_fp8.yaml"
    save_recipe(
        Recipe(
            model_path=str(tiny_moe_fp8_dir),
            output_dir=str(tmp_path / "bad_s0_fp8_out"),
            storage="shared_posix",
            ignore_mode="preserve_source",
            stage0_transform=TransformConfig(method="hadamard", scope="stage0_global", block_size=32, mode="offline_only"),
            overrides=[OverrideRule(pattern="*q_proj*", scheme=QuantScheme(ignore=True), ignore_mode="preserve_source")],
        ),
        bad_fp8_recipe,
    )
    assert main(["quantize", "--recipe", str(bad_fp8_recipe)]) == 1

    # 3. Stage-0 R1 + tied lm_head + non-unit model.norm.weight must fail fast
    bad_tied_dir = tmp_path / "bad_tied_non_unit"
    shutil.copytree(tiny_dense_tied_dir, bad_tied_dir)
    t_idx = json.loads((bad_tied_dir / "model.safetensors.index.json").read_text())
    norm_sh = bad_tied_dir / t_idx["weight_map"]["model.norm.weight"]
    td_n = {}
    with safe_open(norm_sh, framework="pt", device="cpu") as f:
        for k in f.keys():
            td_n[k] = f.get_tensor(k)
    td_n["model.norm.weight"] = torch.linspace(0.5, 2.0, td_n["model.norm.weight"].shape[0], dtype=torch.bfloat16)
    save_file(td_n, norm_sh)
    bad_tied_recipe = tmp_path / "bad_tied_s0.yaml"
    save_recipe(
        Recipe(
            model_path=str(bad_tied_dir),
            output_dir=str(tmp_path / "bad_tied_s0_out"),
            stage0_transform=TransformConfig(method="hadamard", scope="stage0_global", block_size=32, mode="offline_only"),
        ),
        bad_tied_recipe,
    )
    assert main(["quantize", "--recipe", str(bad_tied_recipe)]) == 1


def test_cli_deepseek_mla_diagnose_quantize_validate_e2e(tmp_path: Path) -> None:
    from quantools.cli import main
    from quantools.schema.recipe import Recipe

    model_dir = tmp_path / "synthetic_deepseek_mla"
    model_dir.mkdir()
    gen = torch.Generator().manual_seed(909)
    h, q_rank, kv_rank, n_heads, nope_d, rope_d, v_d, inter, vocab = 96, 32, 32, 4, 16, 8, 16, 64, 128

    def randn(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16)

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": randn(vocab, h),
    }
    for l_idx in range(2):
        p = f"model.layers.{l_idx}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones(h, dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.q_a_proj.weight"] = randn(q_rank, h)
        tensors[f"{p}.self_attn.q_a_layernorm.weight"] = torch.ones(q_rank, dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.q_b_proj.weight"] = randn(n_heads * (nope_d + rope_d), q_rank)
        tensors[f"{p}.self_attn.kv_a_proj_with_mqa.weight"] = randn(kv_rank + rope_d, h)
        tensors[f"{p}.self_attn.kv_a_layernorm.weight"] = torch.ones(kv_rank, dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.kv_b_proj.weight"] = randn(n_heads * (nope_d + v_d), kv_rank)
        tensors[f"{p}.self_attn.o_proj.weight"] = randn(h, n_heads * v_d)
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones(h, dtype=torch.bfloat16)
        tensors[f"{p}.mlp.gate.weight"] = randn(4, h)
        tensors[f"{p}.mlp.shared_experts.gate_proj.weight"] = randn(inter, h)
        tensors[f"{p}.mlp.shared_experts.up_proj.weight"] = randn(inter, h)
        tensors[f"{p}.mlp.shared_experts.down_proj.weight"] = randn(h, inter)
        for e in range(4):
            tensors[f"{p}.mlp.experts.{e}.gate_proj.weight"] = randn(inter, h)
            tensors[f"{p}.mlp.experts.{e}.up_proj.weight"] = randn(inter, h)
            tensors[f"{p}.mlp.experts.{e}.down_proj.weight"] = randn(h, inter)
    tensors["model.norm.weight"] = torch.ones(h, dtype=torch.bfloat16)
    tensors["lm_head.weight"] = randn(vocab, h)

    save_file(tensors, model_dir / "model.safetensors")
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v3",
                "num_hidden_layers": 2,
                "hidden_size": h,
                "num_attention_heads": n_heads,
                "num_key_value_heads": n_heads,
                "q_lora_rank": q_rank,
                "kv_lora_rank": kv_rank,
                "qk_nope_head_dim": nope_d,
                "qk_rope_head_dim": rope_d,
                "v_head_dim": v_d,
                "num_experts_per_tok": 2,
                "vocab_size": vocab,
                "tie_word_embeddings": False,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )

    run_dir = tmp_path / "mla_run"
    cfg_path = tmp_path / "mla_cfg.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "base_scheme: w4a8_kv8_head",
                "storage: shared_posix",
                "calib_data: synthetic",
                "defaults:",
                "  w_bits: 4",
                "  w_type: int",
                "  w_strategy: group",
                "  group_size: 32",
                "  a_bits: 8",
                "  a_type: int",
                "  a_dynamic: false",
                "  a_strategy: tensor",
                "kv_cache:",
                "  bits: 8",
                "  type: float",
                "  float_dtype: fp8_e4m3",
                "  strategy: head",
                f"output_dir: {run_dir / 'output'}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert main(["run", "--auto", "--model", str(model_dir), "--config", str(cfg_path)]) == 0
    out_dir = run_dir / "output"
    assert validate_checkpoint(out_dir).ok is True

    metrics_data = json.loads((run_dir / "metrics.json").read_text())
    assert "o_proj" in metrics_data["component_matrix"]
    assert "kv_cache" in metrics_data["component_matrix"]
    out_cfg = json.loads((out_dir / "config.json").read_text())
    assert out_cfg["quantization_config"]["kv_cache_scheme"]["head_dim"] == kv_rank
    assert out_cfg["quantization_config"]["kv_cache_scheme"]["is_mla"] is True
    out_idx = json.loads((out_dir / "model.safetensors.index.json").read_text())
    assert "model.layers.0.self_attn.kv_latent_scale" in out_idx["weight_map"]
    assert "model.layers.0.self_attn.k_pe_scale" in out_idx["weight_map"]


def test_cli_tied_lm_head_unit_local_rotation_and_ct_fp4_input(
    tiny_dense_tied_dir: Path,
    tmp_path: Path,
) -> None:
    from quantools.cli import main
    from quantools.export.packer import pack_int4_to_int32
    from quantools.schema.recipe import OverrideRule, QuantScheme, Recipe

    # 1. Critical #6: tied lm_head + unit_local rotation (both hadamard and spinquant)
    for rot_method in ("hadamard", "spinquant"):
        out_dir = tmp_path / f"tied_rot_{rot_method}"
        recipe_path = tmp_path / f"tied_rot_{rot_method}.yaml"
        recipe = Recipe(
            model_path=str(tiny_dense_tied_dir),
            output_dir=str(out_dir),
            storage="shared_posix",
            defaults=QuantScheme(w_bits=4, w_type="int", w_strategy="group", group_size=32),
            overrides=[
                OverrideRule(pattern="*embed_tokens*", scheme=QuantScheme(ignore=True)),
                OverrideRule(
                    pattern="lm_head",
                    scheme=QuantScheme(w_bits=8, w_strategy="channel", group_size=None),
                    transform=TransformConfig(
                        method=rot_method, scope="unit_local", block_size=32, mode="auto_fuse_or_online", steps=5
                    ),
                ),
            ],
        )
        save_recipe(recipe, recipe_path)
        assert main(["quantize", "--recipe", str(recipe_path)]) == 0
        rep = validate_checkpoint(out_dir)
        assert rep.ok is True, rep.errors

        out_cfg = json.loads((out_dir / "config.json").read_text())
        qcfg = out_cfg["quantization_config"]
        assert any(t["target"] == "lm_head" and t["scope"] == "unit_local" for t in qcfg["quantools_transforms"])
        all_targets = [t for g in qcfg["config_groups"].values() for t in g["targets"]]
        assert all_targets.count("model.embed_tokens") == 1
        out_wm = json.loads((out_dir / "model.safetensors.index.json").read_text())["weight_map"]
        assert "model.embed_tokens.weight_scale" not in out_wm

    # 2. Important #1: compressed-tensors .weight_packed FP4 input checkpoint -> quantize + preserve_source
    ct_src = tmp_path / "ct_fp4_e2e_src"
    ct_src.mkdir()
    gen = torch.Generator().manual_seed(505)
    h, vocab, gs = 64, 32, 32
    codes = torch.randint(0, 16, (h, h), generator=gen, dtype=torch.int8) - 8
    packed_q, w_shape = pack_int4_to_int32(codes, signed=True)
    w_scale = torch.full((h, h // gs), 0.1, dtype=torch.bfloat16)
    save_file(
        {
            "model.embed_tokens.weight": torch.randn((vocab, h), generator=gen, dtype=torch.bfloat16),
            "model.layers.0.self_attn.q_proj.weight_packed": packed_q.clone(),
            "model.layers.0.self_attn.q_proj.weight_shape": w_shape.clone(),
            "model.layers.0.self_attn.q_proj.weight_scale": w_scale.clone(),
            "model.layers.0.self_attn.k_proj.weight_packed": packed_q.clone(),
            "model.layers.0.self_attn.k_proj.weight_shape": w_shape.clone(),
            "model.layers.0.self_attn.k_proj.weight_scale": w_scale.clone(),
            "model.layers.0.self_attn.v_proj.weight_packed": packed_q.clone(),
            "model.layers.0.self_attn.v_proj.weight_shape": w_shape.clone(),
            "model.layers.0.self_attn.v_proj.weight_scale": w_scale.clone(),
            "model.layers.0.self_attn.o_proj.weight_packed": packed_q.clone(),
            "model.layers.0.self_attn.o_proj.weight_shape": w_shape.clone(),
            "model.layers.0.self_attn.o_proj.weight_scale": w_scale.clone(),
            "model.norm.weight": torch.ones(h, dtype=torch.bfloat16),
            "lm_head.weight": torch.randn((vocab, h), generator=gen, dtype=torch.bfloat16),
        },
        ct_src / "model.safetensors",
    )
    (ct_src / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "num_hidden_layers": 1,
                "hidden_size": h,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "vocab_size": vocab,
                "tie_word_embeddings": False,
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "config_groups": {
                        "g0": {
                            "format": "pack-quantized",
                            "targets": ["Linear"],
                            "weights": {"num_bits": 4, "type": "float", "float_dtype": "fp4_e2m1", "group_size": gs},
                        }
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    ct_out = tmp_path / "ct_fp4_e2e_out"
    ct_recipe = tmp_path / "ct_fp4_e2e_recipe.yaml"
    save_recipe(
        Recipe(
            model_path=str(ct_src),
            output_dir=str(ct_out),
            storage="shared_posix",
            ignore_mode="preserve_source",
            defaults=QuantScheme(w_bits=8, w_type="int", w_strategy="channel", group_size=None),
            overrides=[
                OverrideRule(pattern="*embed_tokens*", scheme=QuantScheme(ignore=True)),
                OverrideRule(
                    pattern="model.layers.0.self_attn.q_proj",
                    scheme=QuantScheme(ignore=True),
                    ignore_mode="preserve_source",
                ),
            ],
        ),
        ct_recipe,
    )
    assert main(["quantize", "--recipe", str(ct_recipe)]) == 0
    assert validate_checkpoint(ct_out).ok is True
    ct_wm = json.loads((ct_out / "model.safetensors.index.json").read_text())["weight_map"]
    assert "model.layers.0.self_attn.q_proj.weight_packed" in ct_wm
    assert "model.layers.0.self_attn.q_proj.weight_shape" in ct_wm
    assert "model.layers.0.self_attn.k_proj.weight" in ct_wm


def _dist_after_report_and_cache_sync_worker(
    rank: int,
    world_size: int,
    port: int,
    model_dir_str: str,
    run_dir_str: str,
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        import quantools.cli as cli_mod
        from quantools.diagnostics.sensitivity import DiagnosticReport
        from quantools.distributed import init_dist_context

        dist_ctx = init_dist_context(backend="gloo")
        run_dir = Path(run_dir_str)
        recipe = load_recipe(run_dir / "recipe.yaml")
        before_report = DiagnosticReport.load_json(run_dir / "metrics.json")

        # Important #3: asymmetric cache (pre-populate rank 0 only!) must sync missing_indices cleanly without deadlock
        topo, loader, _, cache, _, engine = cli_mod._build_engine(
            Path(model_dir_str), recipe, dist_ctx, run_dir / ".asym_cache"
        )
        from quantools.schema.types import ActivationBatch

        if rank == 0:
            cache.put("model.layers.3", ActivationBatch(hidden_states=torch.ones(2, 4, topo.hidden_size, dtype=torch.bfloat16)))
        calib_tokens = cli_mod.load_calibration_tokens(recipe.calib_data, Path(model_dir_str), max_samples=4)
        cli_mod._populate_missing_cache(engine, loader, recipe, calib_tokens, {"model.layers.3"}, {})
        assert "model.layers.3" in cache

        # Critical #1: num_layers=10 (> 8) triggers LP _compute_after_report across 2 ranks on 1 MoE unit without hanging!
        after_rep = cli_mod._compute_after_report(
            run_dir, recipe, before_report, ["model.layers.3"], dist_ctx
        )
        assert any(m.unit_name == "model.layers.3" for m in after_rep.unit_metrics)
    finally:
        dist.destroy_process_group()


def test_cli_distributed_2rank_compute_after_report_over_8_layers_and_cache_sync(tmp_path: Path) -> None:
    from quantools.cli import main
    from quantools.diagnostics.sensitivity import DiagnosticReport
    from quantools.schema.recipe import QuantScheme, Recipe
    from quantools.schema.types import UnitMetrics

    # Build a 10-layer (> 8) tiny MoE checkpoint
    model_dir = tmp_path / "moe_10_layers"
    model_dir.mkdir()
    gen = torch.Generator().manual_seed(777)
    h, inter, kv, vocab, n_exp = 32, 32, 16, 64, 2

    def randn(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16)

    tensors: dict[str, torch.Tensor] = {"model.embed_tokens.weight": randn(vocab, h)}
    unit_names = ["model.embed_tokens"]
    for i in range(10):
        p = f"model.layers.{i}"
        unit_names.append(p)
        tensors[f"{p}.input_layernorm.weight"] = torch.ones(h, dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.q_proj.weight"] = randn(h, h)
        tensors[f"{p}.self_attn.k_proj.weight"] = randn(kv, h)
        tensors[f"{p}.self_attn.v_proj.weight"] = randn(kv, h)
        tensors[f"{p}.self_attn.o_proj.weight"] = randn(h, h)
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones(h, dtype=torch.bfloat16)
        tensors[f"{p}.mlp.gate.weight"] = randn(n_exp, h)
        for e in range(n_exp):
            tensors[f"{p}.mlp.experts.{e}.gate_proj.weight"] = randn(inter, h)
            tensors[f"{p}.mlp.experts.{e}.up_proj.weight"] = randn(inter, h)
            tensors[f"{p}.mlp.experts.{e}.down_proj.weight"] = randn(h, inter)
    tensors["model.norm.weight"] = torch.ones(h, dtype=torch.bfloat16)
    tensors["lm_head.weight"] = randn(vocab, h)
    unit_names.extend(["model.norm", "lm_head"])

    save_file(tensors, model_dir / "model.safetensors")
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "tiny_moe",
                "num_hidden_layers": 10,
                "hidden_size": h,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "vocab_size": vocab,
                "num_routed_experts": n_exp,
                "num_experts_per_tok": 1,
                "tie_word_embeddings": False,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )

    run_dir = tmp_path / "lp_10_run"
    run_dir.mkdir()
    recipe = Recipe(
        model_path=str(model_dir),
        output_dir=str(run_dir / "output"),
        storage="rank0_scatter_gather",
        forward_mode="layer_stream",
        calib_data="synthetic",
        calib_samples=2,
        defaults=QuantScheme(w_bits=4, w_type="int", w_strategy="group", group_size=16),
    )
    save_recipe(recipe, run_dir / "recipe.yaml")
    dummy_metrics = [
        UnitMetrics(u, 5.0, 4.0, 3.0, 0.1, 20.0, 0.01, 0.99, 20.0) for u in unit_names
    ]
    DiagnosticReport(unit_metrics=dummy_metrics, component_matrix={}, topk_e2e={}).save_json(run_dir / "metrics.json")

    port = _find_free_port()
    mp.spawn(
        _dist_after_report_and_cache_sync_worker,
        args=(2, port, str(model_dir), str(run_dir)),
        nprocs=2,
        join=True,
    )


def _dist_pp_tied_and_shared_posix_worker(
    rank: int,
    world_size: int,
    port: int,
    tied_model_str: str,
    diag_run_str: str,
    sp_recipe_str: str,
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        import quantools.cli as cli_mod

        # 1. Important #2: PP + rank0_scatter_gather diagnose + quantize on tied model (lm_head on rank 1)
        rc_d = cli_mod.main(
            [
                "diagnose",
                "--model",
                tied_model_str,
                "--base-scheme",
                "w4a16",
                "--out",
                diag_run_str,
                "--storage",
                "rank0_scatter_gather",
                "--forward-mode",
                "pp",
                "--top-k-e2e",
                "2",
            ]
        )
        assert rc_d == 0
        rc_q1 = cli_mod.main(["quantize", "--recipe", str(Path(diag_run_str) / "recipe.yaml")])
        assert rc_q1 == 0

        # 2. Important #6: PP + shared_posix writes non-rank-0 unit shards directly without _send_tensor_dict
        orig_send = cli_mod._send_tensor_dict

        def _forbid_shard_send(*args: object, **kwargs: object) -> None:
            raise AssertionError("PP + shared_posix must write shards directly without sending to rank 0")

        cli_mod._send_tensor_dict = _forbid_shard_send  # type: ignore[assignment]
        try:
            rc_q2 = cli_mod.main(["quantize", "--recipe", sp_recipe_str])
            assert rc_q2 == 0
        finally:
            cli_mod._send_tensor_dict = orig_send  # type: ignore[assignment]
    finally:
        dist.destroy_process_group()


def test_cli_distributed_2rank_pp_tied_lm_head_and_shared_posix_direct_write(
    tiny_dense_tied_dir: Path,
    tmp_path: Path,
) -> None:
    from quantools.schema.recipe import OverrideRule, QuantScheme, Recipe

    diag_run = tmp_path / "pp_tied_diag"
    sp_out = tmp_path / "pp_shared_posix_out"
    sp_recipe = tmp_path / "pp_shared_posix_recipe.yaml"
    save_recipe(
        Recipe(
            model_path=str(tiny_dense_tied_dir),
            output_dir=str(sp_out),
            storage="shared_posix",
            forward_mode="pp",
            defaults=QuantScheme(w_bits=4, w_type="int", w_strategy="group", group_size=32),
            overrides=[OverrideRule(pattern="*embed_tokens*", scheme=QuantScheme(ignore=True))],
        ),
        sp_recipe,
    )

    port = _find_free_port()
    mp.spawn(
        _dist_pp_tied_and_shared_posix_worker,
        args=(2, port, str(tiny_dense_tied_dir), str(diag_run), str(sp_recipe)),
        nprocs=2,
        join=True,
    )
    metrics = json.loads((diag_run / "metrics.json").read_text())
    assert "lm_head" in metrics["topk_e2e"]
    lm_m = next(m for m in metrics["unit_metrics"] if m["unit_name"] == "lm_head")
    assert lm_m["e2e_kl_div"] is not None
    assert validate_checkpoint(Path(load_recipe(diag_run / "recipe.yaml").output_dir)).ok is True
    assert validate_checkpoint(sp_out).ok is True
