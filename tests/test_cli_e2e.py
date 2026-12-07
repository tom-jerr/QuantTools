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
