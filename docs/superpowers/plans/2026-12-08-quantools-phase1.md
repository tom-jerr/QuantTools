# QuanTools Phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `QuanTools` Phase 1 — a multi-node, SM80-compatible, storage-agnostic PTQ orchestration toolchain for 7B–671B+ MoE LLMs supporting BF16 / Block-FP8 / Native FP4 inputs, pluggable quantization backends (`llm-compressor`, `auto-round`, rotation smoothing, multi-granularity KV cache, native fast-paths), sensitivity diagnostics with 4-chart anomaly visualization, external eval feedback hot-swapping, and validated `compressed-tensors` export.

**Architecture:** A thin layer-streaming distributed orchestrator (`torchrun` + lazy safetensors decoding + `shared_posix` / `rank0_scatter_gather` transport) decomposes models into independent `LayerUnit`s (skipping MTP in Phase 1), dispatches each unit across DDP / MoE-EP / LP to pluggable quantization and transform backends, runs forward-only sensitivity profiling + Top-$K$ exact leave-one-in KL/PPL replay to drive an adaptive `recipe.yaml` and HTML/PNG anomaly charts, and exports per-unit `compressed-tensors` shards with O(1) index merge for minute-level partial-layer hot-swapping.

**Tech Stack:** Python 3.10+, PyTorch (`torch.distributed` / `torchrun`), `safetensors`, `pydantic` v2, `pyyaml`, `numpy`, `matplotlib`, `plotly`, optional `llm-compressor` / `compressed-tensors >= 0.9` / `auto-round`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-08-quantools-architecture-design.md`

## Global Constraints

- Target GPU architecture is NVIDIA A100/A800 (SM80): all FP8/FP4 calibration, fake-quant, and dequant math must run via SM80-compatible BF16/FP32/Triton paths without assuming SM90 FP8 GEMMs.
- Aggregate cluster VRAM may be smaller than the full model: layer-streaming offload (1 `LayerUnit` or expert slice in VRAM at a time) is the P0 primary execution path.
- Shared POSIX filesystem is not guaranteed: every load/save path must work under both `rank0_scatter_gather` (default) and `shared_posix`.
- Input checkpoints include BF16/FP16, native 128×128 Block-FP8 (`weight_scale_inv`), and native block FP4 (e.g., Kimi-K3 / NVFP4 / MXFP4).
- Phase 1 ignores MTP modules (`passthrough_mtp: "copy" | "drop"`, default `"copy"`), does not build a 671B distributed backward engine (all Phase 1 diagnostics and SpinQuant are forward-only or single-unit block-local), and does not build an in-process generative benchmark engine (weights are handed to the inference engine team; external `eval_results.json` feeds back into hot-swap).
- Export format strictly follows `compressed-tensors >= 0.9` per-`config_groups` `format` conventions (`pack-quantized`, `int-quantized`, `float-quantized`, `dense`) plus documented KV scale & online rotation extensions, validated before delivery.
- `llm-compressor` is invoked strictly at per-`LayerUnit` / per-module scope, never via monolithic whole-model `oneshot()`.

## Review Focus

1. **Tied `lm_head` + `embed_tokens` with rotation override (`tie_word_embeddings=True`)**: Offline-fusing a rotation into `lm_head.weight` would silently corrupt `embed_tokens`; rotation must detect tied weights, refuse destructive offline fusion, keep `embed_tokens` intact, and emit an online `quantools_transforms` descriptor (pinned in Task 4).
2. **Non-power-of-2 or non-divisible dimensions in Hadamard rotation / 1D `group` KV cache**: Dimensions where `dim % block_size != 0`, `block_size` is not a power of 2, or `head_dim % group_size != 0` must fail fast with a clear `ValueError` naming the offending dimension and divisor rather than silently truncating/misaligning (pinned in Task 4).
3. **Partial hot-swap (`quantize --layers`) toggling Stage-0 global `R1` or clobbering untouched `config_groups`**: Hot-swap must reject Stage-0 `R1` diffs with an actionable error requiring a full run, leave untouched layer shard files unmodified, and merge `config_groups` without overlap or missing layers (pinned in Task 6).
4. **Non-multiple matrix shapes in Block-FP8/FP4 source dequantization (`out_features % 128 != 0`) and `ignore_mode: preserve_source` vs `upcast_bf16`**: Block decoders must handle tail blocks without reshape errors; `preserve_source` must copy both `weight` and `weight_scale_inv` verbatim, while `upcast_bf16` must emit BF16 with stale scale keys removed (pinned in Tasks 2 & 6).
5. **Dead MoE experts receiving 0 calibration tokens & NaN/Inf protection**: Experts with 0 routed tokens must fall back cleanly to weight-only RTN (logged in manifest/diagnostics) instead of dividing by zero in GPTQ/AWQ/AutoRound/$\mu$-ratio, and `CheckpointValidator` must reject any NaN/Inf tensor (pinned in Tasks 5, 6, and 7).

---

## File Structure

```text
QuanTools/
├── pyproject.toml                       # Package metadata, core deps, optional extras [llmcompressor, autoround, dev]
├── src/quantools/
│   ├── __init__.py
│   ├── schema/
│   │   ├── __init__.py
│   │   ├── recipe.py                    # Recipe YAML Pydantic models & loader/saver with comments
│   │   └── types.py                     # LayerUnit, TensorRef, ActivationBatch, QuantizedUnitResult, UnitMetrics, DistContext
│   ├── io/
│   │   ├── __init__.py
│   │   ├── decoder.py                   # SourceWeightDecoder (BF16/FP16, Block-FP8, FP4 + custom decoder registry)
│   │   └── loader.py                    # LazyShardLoader & StorageTransport (shared_posix | rank0_scatter_gather)
│   ├── topology/
│   │   ├── __init__.py
│   │   └── adapter.py                   # TopologyAdapter (Dense, MoE, MLA+MoE, tie_word_embeddings, MTP copy/drop)
│   ├── distributed/
│   │   ├── __init__.py
│   │   ├── context.py                   # torchrun DistContext init & single-process local CI fallback
│   │   ├── cache.py                     # ActivationCache (gpu_stream | shm | disk)
│   │   └── engine.py                    # LayerStreamingEngine (P0 streaming, prefetch, DDP, MoE EP, LP, optional PP)
│   ├── telemetry/
│   │   ├── __init__.py
│   │   └── profiler.py                  # StageProfiler (per-layer IO/comm/compute/VRAM timing & JSON export)
│   ├── transforms/
│   │   ├── __init__.py
│   │   ├── rotation.py                  # Stage-0 R1, unit-local R2/R3/R4 & lm_head Hadamard/QuaRot/Block-SpinQuant
│   │   └── kv_cache.py                  # Multi-granularity KV Calibrator (tensor/token/head/channel/group/block + MLA)
│   ├── backends/
│   │   ├── __init__.py
│   │   ├── registry.py                  # LayerQuantBackend protocol & BackendRegistry (with native_* override)
│   │   ├── native_rtn.py                # SM80-safe RTN / W-A fake-quant reference backend
│   │   ├── llm_compressor.py            # Per-unit llm-compressor adapter (RTN/GPTQ/AWQ/FP8/SmoothQuant)
│   │   ├── auto_round.py                # Per-unit native auto-round adapter
│   │   └── native/__init__.py           # Fast-path override plugin namespace
│   ├── export/
│   │   ├── __init__.py
│   │   ├── packer.py                    # compressed-tensors >= 0.9 per-group weight/scale packer
│   │   ├── exporter.py                  # ShardExporter (per-unit shards, O(1) index/config merge, hot-swap, manifest)
│   │   └── validator.py                 # CheckpointValidator (NaN/Inf, shapes, coverage, transforms)
│   ├── diagnostics/
│   │   ├── __init__.py
│   │   ├── metrics.py                   # mu_ratio, kurtosis, weight rel-L2/SQNR, output MSE/cosine/SQNR
│   │   ├── sensitivity.py               # 1-pass streaming profiler + Top-K exact leave-one-in E2E KL & PPL replay
│   │   ├── policy.py                    # MAD/threshold outlier policy -> recipe.yaml & external eval feedback patcher
│   │   └── visualizer.py                # 300 DPI PNG + interactive Plotly HTML (4 annotated charts)
│   ├── qat/__init__.py                  # Phase 2 FakeQuantModule & QATExecutor protocol reservation
│   └── cli.py                           # CLI: diagnose | quantize | feedback | run | validate
└── tests/
    ├── conftest.py                      # Synthetic TinyMoE safetensors checkpoint fixtures (BF16/FP8/FP4 + MTP)
    ├── test_schema_and_topology.py
    ├── test_io_and_decoders.py
    ├── test_distributed_engine.py
    ├── test_transforms_rotation_kv.py
    ├── test_backends_and_registry.py
    ├── test_export_and_validator.py
    ├── test_diagnostics_policy_viz.py
    └── test_cli_e2e.py
```

---

### Task 1: Repo Setup, Core Schemas, Topology Adapter & Synthetic `TinyMoE` Fixtures

**Files:**
- Create: `pyproject.toml`
- Create: `src/quantools/__init__.py`
- Create: `src/quantools/schema/__init__.py`
- Create: `src/quantools/schema/recipe.py`
- Create: `src/quantools/schema/types.py`
- Create: `src/quantools/topology/__init__.py`
- Create: `src/quantools/topology/adapter.py`
- Create: `tests/conftest.py`
- Test: `tests/test_schema_and_topology.py`

**Interfaces:**
- Consumes: none (foundation task)
- Produces:
  - `schema.recipe`: `QuantScheme`, `KVCacheConfig`, `TransformConfig`, `OverrideRule`, `EvalGateConfig`, `Recipe` with `load_recipe(path: Path) -> Recipe`, `save_recipe(recipe: Recipe, path: Path, comments: dict[str, str] | None = None) -> None`, `resolve_unit_config(recipe: Recipe, unit_name: str, module_name: str) -> ResolvedModuleConfig`
  - `schema.types`: `UnitKind` (`"embed" | "decoder" | "final_norm" | "lm_head" | "mtp"`), `TensorRef(key: str, shard_file: str, scale_key: str | None, global_scale_key: str | None, source_format: str)`, `LayerUnit(index: int, name: str, kind: UnitKind, tensor_refs: dict[str, TensorRef], moe_experts: dict[int, dict[str, TensorRef]], tied_to: str | None)`, `ActivationBatch`, `QuantizedUnitResult`, `UnitMetrics`, `DistContext`
  - `topology.adapter`: `ModelTopology(model_type: str, num_layers: int, num_kv_heads: int, head_dim: int, hidden_size: int, is_mla: bool, tie_word_embeddings: bool, units: list[LayerUnit], mtp_refs: dict[str, TensorRef])`, `parse_topology(model_dir: Path, passthrough_mtp: Literal["copy", "drop"] = "copy") -> ModelTopology`
  - `tests/conftest.py`: pytest fixtures `tiny_moe_bf16_dir`, `tiny_moe_fp8_dir`, `tiny_moe_fp4_dir`, `tiny_dense_tied_dir` (4 decoder layers, 4 routed experts + 1 shared expert, 1 MTP layer `model.layers.4.*`, `lm_head`, real `safetensors` shards + `model.safetensors.index.json` + `config.json`)

- [ ] **Step 1: Initialize git repo, commit approved spec, and set up `.venv` + `pyproject.toml`**

Initialize git in `/home/lzy/QuanTools`, add `.gitignore` (`.venv/`, `__pycache__/`, `*.egg-info/`, `.pytest_cache/`, `runs/`), commit `docs/superpowers/specs/2026-12-08-quantools-architecture-design.md`, create `pyproject.toml` (`name = "quantools"`, `requires-python = ">=3.10"`, core deps: `torch`, `safetensors`, `pydantic>=2.0`, `pyyaml`, `numpy`, `matplotlib`, `plotly`; optional extras `llmcompressor`, `autoround`, `dev = ["pytest"]`), and install in editable mode into `.venv`.

- [ ] **Step 2: Write failing tests in `tests/conftest.py` and `tests/test_schema_and_topology.py`**

```python
def test_recipe_roundtrip_and_override_resolution(tmp_path):
    # Validates defaults, kv_cache strategies (tensor/token/head/channel/group/block),
    # ignore_mode (preserve_source/upcast_bf16), passthrough_mtp (copy/drop),
    # glob match precedence on overrides (e.g. lm_head, *.mlp.gate, model.layers.2.mlp.experts.*).
    ...

def test_parse_topology_moe_with_mtp_copy_and_drop(tiny_moe_bf16_dir):
    topo_copy = parse_topology(tiny_moe_bf16_dir, passthrough_mtp="copy")
    assert topo_copy.num_layers == 4
    assert [u.kind for u in topo_copy.units] == ["embed", "decoder", "decoder", "decoder", "decoder", "final_norm", "lm_head"]
    assert len(topo_copy.units[1].moe_experts) == 4
    assert len(topo_copy.mtp_refs) > 0  # model.layers.4.* captured in mtp_refs, excluded from units

    topo_drop = parse_topology(tiny_moe_bf16_dir, passthrough_mtp="drop")
    assert topo_drop.mtp_refs == {}

def test_parse_topology_detects_tied_lm_head(tiny_dense_tied_dir):
    topo = parse_topology(tiny_dense_tied_dir)
    assert topo.tie_word_embeddings is True
    lm_head = next(u for u in topo.units if u.kind == "lm_head")
    assert lm_head.tied_to == "model.embed_tokens.weight"
```

- [ ] **Step 3: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_schema_and_topology.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'quantools'`

- [ ] **Step 4: Implement `schema/recipe.py`, `schema/types.py`, and `topology/adapter.py`**

- `schema/recipe.py`: Define Pydantic v2 models matching Section 4.2.5 (`QuantScheme`, `KVCacheConfig` with `strategy: Literal["tensor", "token", "head", "channel", "group", "block"]`, `hook_point: Literal["post_rope", "pre_rope"] = "post_rope"`, `TransformConfig` with `scope: Literal["stage0_global", "unit_local"]`, `OverrideRule`, `Recipe` including `storage: Literal["rank0_scatter_gather", "shared_posix"] = "rank0_scatter_gather"`, `passthrough_mtp: Literal["copy", "drop"] = "copy"`, `ignore_mode: Literal["preserve_source", "upcast_bf16"] = "preserve_source"`, `error_propagation: bool = True`, `forward_mode: Literal["layer_stream", "pp"] = "layer_stream"`). `resolve_unit_config` applies `defaults` then matching `overrides` in order using `fnmatch`.
- `schema/types.py`: Define dataclasses `TensorRef`, `LayerUnit`, `ActivationBatch`, `QuantizedUnitResult`, `UnitMetrics`, `DistContext`.
- `topology/adapter.py`: `parse_topology` reads only `config.json` and `model.safetensors.index.json` (or single `model.safetensors` header via `safe_open(...).keys()`, never loading tensors). Pairs `*.weight` with `*.weight_scale_inv` / `*.weight_scale` / `*.weight_packed`. Detects MoE experts (`experts.{e}.*`), MLA (`kv_a_proj_with_mqa`), tied `lm_head`, and separates MTP keys (`layer_idx >= num_hidden_layers` or `*.mtp.*`).

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_schema_and_topology.py -v`
Expected: PASS (3 passed)

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml src/quantools/ tests/conftest.py tests/test_schema_and_topology.py
git commit -m "feat: add recipe schema, core types, topology adapter, and TinyMoE fixtures"
```

---

### Task 2: Multi-Format `SourceWeightDecoder` & Storage-Agnostic `LazyShardLoader`

**Files:**
- Create: `src/quantools/io/__init__.py`
- Create: `src/quantools/io/decoder.py`
- Create: `src/quantools/io/loader.py`
- Test: `tests/test_io_and_decoders.py`

**Interfaces:**
- Consumes: `schema.types.TensorRef`, `schema.types.LayerUnit`, `schema.types.DistContext`, `topology.adapter.ModelTopology`
- Produces:
  - `io.decoder`: `SourceWeightDecoder` protocol (`decode(weight: Tensor, scale: Tensor | None, global_scale: Tensor | None, meta: dict) -> Tensor`), `DecoderRegistry` (`register(name, decoder)`, `decode_tensor_ref(raw_tensors: dict[str, Tensor], ref: TensorRef, target_dtype: torch.dtype = torch.bfloat16) -> Tensor`), built-in decoders: `bf16`/`fp16`, `block_fp8` (128×128 `weight_scale_inv`, arbitrary tail shapes), `nvfp4`/`mxfp4`/`kimi_fp4` (4-bit packed nibble E2M1 LUT + block scale + optional global scale, SM80-safe)
  - `io.loader`: `LazyShardLoader(model_dir: Path, topology: ModelTopology, decoder_registry: DecoderRegistry)` with `load_unit_tensors(unit: LayerUnit, expert_ids: list[int] | None = None, decode: bool = True, device: torch.device = torch.device("cpu")) -> dict[str, Tensor]` and `load_raw_tensors(refs: list[TensorRef]) -> dict[str, Tensor]`; `StorageTransport(mode: Literal["shared_posix", "rank0_scatter_gather"], dist_ctx: DistContext)` with `fetch_unit_weights(loader: LazyShardLoader | None, unit: LayerUnit, assigned_experts: list[int] | None, decode: bool = True) -> dict[str, Tensor]` and `gather_unit_shards(local_tensors: dict[str, Tensor], output_dir: Path, unit_name: str) -> Path | None`

- [ ] **Step 1: Write failing tests in `tests/test_io_and_decoders.py`**

```python
def test_block_fp8_decode_handles_non_divisible_tail_shapes():
    # Review Focus #4: shape [130, 260] with block_size [128, 128] -> scale shape [2, 3].
    # Assert max abs error < 1e-2 against reference BF16 and output shape == (130, 260).
    ...

def test_native_fp4_kimi_decoder_accuracy_and_custom_registration(tiny_moe_fp4_dir):
    # Decode packed uint8/int32 E2M1 FP4 weights + block scales (+ optional global_scale)
    # on CPU/SM80 without SM90 FP8/FP4 hardware ops; assert close to ground-truth tensor.
    ...

def test_lazy_loader_preserve_source_vs_decode_bf16(tiny_moe_fp8_dir):
    # decode=False preserves weight + weight_scale_inv untouched;
    # decode=True returns BF16 weight without scale_inv key.
    ...

def test_storage_transport_rank0_scatter_gather_without_shared_fs(tiny_moe_bf16_dir, tmp_path):
    # Spawn 2 Gloo ranks via torch.multiprocessing: only rank 0 has model_dir (rank 1 gets loader=None).
    # Rank 0 scatters experts [0,1] to rank 0 and [2,3] to rank 1, then gathers quantized shards back to rank 0.
    # Assert rank 1 received only its 2 experts and rank 0 wrote the complete unit shard.
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_io_and_decoders.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'quantools.io'`

- [ ] **Step 3: Implement `io/decoder.py` and `io/loader.py`**

- `io/decoder.py`: Implement E2M1 16-entry FP4 LUT decode (unpacking 2 nibbles per uint8 or 8 nibbles per int32, multiplying by block scale and optional global scale in FP32 then casting to `target_dtype`) and Block-FP8 decode using `ceil(M/bs_m) × ceil(N/bs_n)` padded repeat-interleave sliced back to `(M, N)`. Expose `DecoderRegistry.register("kimi_fp4", ...)` so cluster-specific FP4 layouts drop in cleanly.
- `io/loader.py`: `LazyShardLoader` opens only needed safetensors files via `safe_open(..., framework="pt", device="cpu")` per `LayerUnit`. `StorageTransport` implements `shared_posix` (each rank reads/writes directly) and `rank0_scatter_gather` (rank 0 reads & broadcasts dense unit tensors or point-to-point sends expert slices per rank via `torch.distributed`, then gathers compressed shard dicts back to rank 0 to save).

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_io_and_decoders.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add src/quantools/io/ tests/test_io_and_decoders.py
git commit -m "feat: add BF16/Block-FP8/FP4 source decoders and storage-agnostic lazy loader"
```

---

### Task 3: Distributed Layer-Streaming Engine, `ActivationCache` & `StageProfiler`

**Files:**
- Create: `src/quantools/distributed/__init__.py`
- Create: `src/quantools/distributed/context.py`
- Create: `src/quantools/distributed/cache.py`
- Create: `src/quantools/distributed/engine.py`
- Create: `src/quantools/telemetry/__init__.py`
- Create: `src/quantools/telemetry/profiler.py`
- Test: `tests/test_distributed_engine.py`

**Interfaces:**
- Consumes: `schema.types.*`, `io.loader.LazyShardLoader`, `io.loader.StorageTransport`, `topology.adapter.ModelTopology`
- Produces:
  - `distributed.context`: `init_dist_context(backend: str | None = None) -> DistContext` (reads `RANK`/`WORLD_SIZE`/`LOCAL_RANK` from `torchrun`; falls back cleanly to single-process `world_size=1` when env vars absent)
  - `distributed.cache`: `ActivationCache(mode: Literal["gpu_stream", "shm", "disk"], cache_dir: Path | None, dtype: torch.dtype = torch.bfloat16)` with `put(unit_name: str, batch: ActivationBatch) -> None`, `get(unit_name: str, device: torch.device) -> ActivationBatch`, `evict(unit_name: str) -> None`
  - `distributed.engine`: `partition_experts(num_experts: int, world_size: int, rank: int, token_counts: list[int] | None = None) -> list[int]` (balanced bin-packing when `token_counts` given, modulo fallback otherwise), `partition_layers(unit_names: list[str], world_size: int, rank: int) -> list[str]`, `LayerStreamingEngine(topology: ModelTopology, transport: StorageTransport, cache: ActivationCache, profiler: StageProfiler, dist_ctx: DistContext, forward_mode: Literal["layer_stream", "pp"] = "layer_stream")` with `run_streaming_pass(loader: LazyShardLoader | None, calib_tokens: Tensor, unit_fn: Callable[[LayerUnit, dict[str, Tensor], ActivationBatch], tuple[ActivationBatch, Any]], error_propagation: bool = True, selected_units: set[str] | None = None, prefetch: bool = True) -> dict[str, Any]` and `run_layer_parallel(loader: LazyShardLoader | None, unit_names: list[str], worker_fn: Callable[[LayerUnit, dict[str, Tensor], ActivationBatch], Any]) -> dict[str, Any]`
  - `telemetry.profiler`: `StageProfiler` with context manager `record(unit_name: str, stage: Literal["io_decode", "comm", "compute", "export"])`, `summary() -> dict[str, dict[str, float]]`, `save_json(path: Path) -> None`

- [ ] **Step 1: Write failing tests in `tests/test_distributed_engine.py`**

```python
def test_activation_cache_modes_roundtrip(tmp_path):
    # Verify gpu_stream, shm (tmp dir override), and disk modes preserve tensor values & shapes.
    ...

def test_partition_experts_balanced_and_modulo():
    # Skewed token_counts [100, 10, 90, 5] across 2 ranks balances load ([0, 3] vs [2, 1]).
    ...

def test_layer_streaming_error_propagation_vs_cached_fp(tiny_moe_bf16_dir, tmp_path):
    # With error_propagation=True, perturbed output of layer 0 is seen by layer 1.
    # With error_propagation=False + cached activations, layer 1 sees original FP activation.
    # StageProfiler records non-zero io_decode and compute timings for every unit.
    ...

def test_layer_parallel_and_moe_ep_across_2_ranks(tiny_moe_bf16_dir, tmp_path):
    # 2 Gloo ranks run run_layer_parallel across 4 decoder layers -> each rank processes 2 disjoint layers
    # and gathers complete 4-layer result dict.
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_distributed_engine.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'quantools.distributed'`

- [ ] **Step 3: Implement `distributed/context.py`, `distributed/cache.py`, `telemetry/profiler.py`, and `distributed/engine.py`**

- `engine.py`: Use a 1-slot background `ThreadPoolExecutor(max_workers=1)` when `prefetch=True` to prefetch/fetch `unit[i+1]` into pinned CPU memory while `unit[i]` executes. Free `unit[i]` weights immediately after `unit_fn` completes so peak VRAM stays bounded to 1 unit. `run_layer_parallel` partitions `unit_names` across ranks, executes `worker_fn` on local cached activations, and gathers results via `all_gather_object`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_distributed_engine.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add src/quantools/distributed/ src/quantools/telemetry/ tests/test_distributed_engine.py
git commit -m "feat: add layer-streaming distributed engine, activation cache, and stage profiler"
```

---

### Task 4: Rotation Smoothing (`R1`, `R2`–`R4`, `lm_head`, Block-SpinQuant) & Multi-Granularity KV Cache Calibrator

**Files:**
- Create: `src/quantools/transforms/__init__.py`
- Create: `src/quantools/transforms/rotation.py`
- Create: `src/quantools/transforms/kv_cache.py`
- Test: `tests/test_transforms_rotation_kv.py`

**Interfaces:**
- Consumes: `schema.recipe.KVCacheConfig`, `schema.recipe.TransformConfig`, `schema.types.LayerUnit`
- Produces:
  - `transforms.rotation`: `hadamard_matrix(n: int, device: torch.device, dtype: torch.dtype, seed: int | None = None) -> Tensor`, `apply_block_hadamard(x: Tensor, block_size: int, seed: int | None = None) -> Tensor`, `RotationResult(weights: dict[str, Tensor], online_transforms: list[dict], fused_records: list[dict])`, `apply_unit_rotation(unit: LayerUnit, weights: dict[str, Tensor], calib_inputs: Tensor | None, cfg: TransformConfig) -> RotationResult`, `optimize_block_spinquant(weight: Tensor, calib_x: Tensor, block_size: int, bits: int = 4, steps: int = 50, lr: float = 1e-2) -> Tensor` (single-unit Cayley-SGD orthogonal matrix minimizing fake-quant output reconstruction MSE)
  - `transforms.kv_cache`: `KVCalibResult(scales: dict[str, Tensor], zero_points: dict[str, Tensor], scheme_meta: dict)`, `KVCacheCalibrator(cfg: KVCacheConfig, num_kv_heads: int, head_dim: int, is_mla: bool = False)` with `observe(k_tensor: Tensor, v_tensor: Tensor | None = None, k_pe: Tensor | None = None) -> None` and `finalize(attn_prefix: str) -> KVCalibResult`

- [ ] **Step 1: Write failing tests in `tests/test_transforms_rotation_kv.py`**

```python
def test_hadamard_orthogonality_and_lm_head_tied_safety():
    # Verify H @ H.T == I; verify apply_unit_rotation on untied lm_head produces fused or online transform;
    # Review Focus #1: when unit.tied_to is not None (tied lm_head), offline fusion is NOT applied to
    # embed_tokens and output contains an explicit online quantools_transforms entry.
    ...

def test_rotation_and_kv_reject_non_divisible_dimensions():
    # Review Focus #2: block_size=96 (non-power-of-2) or hidden_size=100 % block_size=64 != 0 raises ValueError;
    # 1D KV group strategy with head_dim=96, group_size=64 raises ValueError naming head_dim & group_size.
    ...

def test_block_spinquant_reduces_outlier_quantization_mse():
    # Construct activation x with 100x outlier channel; run optimize_block_spinquant(W, x, block_size=32, steps=40).
    # Assert learned R is orthogonal (||R.T @ R - I|| < 1e-4) and quantized output MSE < unrotated RTN MSE.
    ...

def test_kv_cache_calibrator_all_6_strategies_and_mla():
    # Assert exact finalized scale shapes for:
    # tensor -> (1,), head -> (num_kv_heads,), channel -> (num_kv_heads, head_dim),
    # group(32) -> (num_kv_heads, head_dim // 32),
    # token -> no static scale tensor + scheme_meta["dynamic"] is True,
    # block([16, 32]) -> no static scale tensor + scheme_meta["dynamic"] is True + block_shape == [16, 32],
    # MLA -> produces kv_latent_scale and k_pe_scale; test minmax, percentile(99.9), mse observers and int4 asymmetric zero_points.
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_transforms_rotation_kv.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'quantools.transforms'`

- [ ] **Step 3: Implement `transforms/rotation.py` and `transforms/kv_cache.py`**

- `rotation.py`: Validate `block_size` is power of 2 and divides feature dim. Implement fast Sylvester Hadamard + optional seeded random sign flip, Cayley retraction $R_{t+1} = (I - \frac{\eta}{2} A)^{-1}(I + \frac{\eta}{2} A) R_t$ ($A = G R^\top - R G^\top$) for single-unit Block-SpinQuant, and enforce `unit.tied_to` guard on `lm_head`. Tag Stage-0 `R1` metadata explicitly as `scope: "stage0_global"`.
- `kv_cache.py`: Implement SM80-safe FP8 (`fp8_e4m3` max 448.0, `fp8_e5m2` max 57344.0), INT8 (`[-127, 127]` sym / `[0, 255]` asym), INT4 (`[-7, 7]` sym / `[0, 15]` asym) scale/zp computation across all 6 granularities, supporting `post_rope` (default) / `pre_rope` hook metadata and MLA latent KV.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_transforms_rotation_kv.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add src/quantools/transforms/ tests/test_transforms_rotation_kv.py
git commit -m "feat: add rotation smoothing (Hadamard/QuaRot/Block-SpinQuant) and multi-granularity KV calibrator"
```

---

### Task 5: Pluggable Backend Registry, Native SM80 Backend & `llm-compressor` / `auto-round` Adapters

**Files:**
- Create: `src/quantools/backends/__init__.py`
- Create: `src/quantools/backends/registry.py`
- Create: `src/quantools/backends/native_rtn.py`
- Create: `src/quantools/backends/llm_compressor.py`
- Create: `src/quantools/backends/auto_round.py`
- Create: `src/quantools/backends/native/__init__.py`
- Test: `tests/test_backends_and_registry.py`

**Interfaces:**
- Consumes: `schema.recipe.ResolvedModuleConfig`, `schema.types.*`, `transforms.rotation`, `transforms.kv_cache`
- Produces:
  - `backends.registry`: `LayerQuantBackend` protocol, `BackendRegistry` (`register(name, backend_cls)`, `get(name) -> LayerQuantBackend`, `list_backends() -> list[str]`), global `DEFAULT_REGISTRY` pre-registering `"native_rtn"`, `"llm_compressor"`, `"auto_round"`
  - `backends.native_rtn`: `NativeRTNBackend` (SM80-safe RTN weight + static/dynamic activation quantization for W4A16, W4A8, W8A8, FP8, W4A4, plus `fake_quantize_tensor(x, scheme)` utility reused by diagnostics!)
  - `backends.llm_compressor`: `LLMCompressorBackend` (per-unit adapter dispatching `rtn`/`gptq`/`awq`/`fp8`/`smoothquant` to `llm-compressor` module-level primitives; gracefully falls back or raises actionable install error if `llmcompressor` not installed; handles 0-token MoE experts via RTN fallback!)
  - `backends.auto_round`: `AutoRoundBackend` (per-unit adapter calling native `auto_round` block optimizer with `iters`, `lr`, `enable_minmax_tuning`, converting output to `QuantizedUnitResult`; handles 0-token MoE experts via RTN fallback!)

- [ ] **Step 1: Write failing tests in `tests/test_backends_and_registry.py`**

```python
def test_registry_override_with_custom_native_fast_path():
    # Register a custom "native_gptq" fast-path backend and verify recipe routing resolves to it.
    ...

def test_native_rtn_backend_combos_w4a16_w4a8_w8a8_fp8():
    # Quantize linear weights + activation scales across W4A16 (group=32), W4A8 (int4+fp8 token),
    # W8A8 (int8 channel + int8 static/dynamic), FP8 (float8_e4m3fn); verify scale shapes & finite values.
    ...

def test_zero_token_moe_expert_falls_back_to_rtn_without_nan():
    # Review Focus #5: pass an ActivationBatch where expert 2 has 0 routed tokens to GPTQ/AWQ/AutoRound path.
    # Assert no ZeroDivisionError/NaN, expert 2 is quantized via RTN fallback, and warning is recorded in result.warnings.
    ...

def test_llm_compressor_and_auto_round_adapters_contract_with_mocks(monkeypatch):
    # Mock upstream llmcompressor / auto_round module APIs to verify per-unit invocation (never oneshot()),
    # hyperparameter forwarding (iters, lr, group_size), and graceful ImportError message when uninstalled.
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_backends_and_registry.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'quantools.backends'`

- [ ] **Step 3: Implement `backends/registry.py`, `backends/native_rtn.py`, `backends/llm_compressor.py`, `backends/auto_round.py`, and `backends/native/__init__.py`**

- `native_rtn.py`: Implement `fake_quantize_tensor` and `quantize_linear_weight` (symmetric/asymmetric, `tensor`/`channel`/`group`, `int`/`float` FP8 E4M3/E5M2 & FP4 E2M1) cleanly in SM80-safe PyTorch so both `NativeRTNBackend` and Task 7's sensitivity profiler share one single source of truth for quantization math.
- `llm_compressor.py` & `auto_round.py`: Lazy-import upstream packages inside `quantize_unit` (so core QuanTools runs without them on CPU/local CI), check for empty/0-token expert calibration inputs before Hessian/block optimization and route dead experts to `NativeRTNBackend` with a recorded warning.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_backends_and_registry.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add src/quantools/backends/ tests/test_backends_and_registry.py
git commit -m "feat: add pluggable backend registry, SM80 native RTN, and llm-compressor/auto-round adapters"
```

---

### Task 6: `compressed-tensors` Shard Exporter, Hot-Swap Merger, Validator & Phase 2 QAT Hook

**Files:**
- Create: `src/quantools/export/__init__.py`
- Create: `src/quantools/export/packer.py`
- Create: `src/quantools/export/exporter.py`
- Create: `src/quantools/export/validator.py`
- Create: `src/quantools/qat/__init__.py`
- Test: `tests/test_export_and_validator.py`

**Interfaces:**
- Consumes: `schema.recipe.Recipe`, `schema.types.QuantizedUnitResult`, `topology.adapter.ModelTopology`
- Produces:
  - `export.packer`: `pack_int4_to_int32(qweight: Tensor) -> tuple[Tensor, Tensor]` (returns `(weight_packed, weight_shape)` in `compressed-tensors >= 0.9` `pack-quantized` layout), `unpack_int32_to_int4(weight_packed: Tensor, weight_shape: Tensor) -> Tensor`, `format_unit_tensors(result: QuantizedUnitResult) -> tuple[dict[str, Tensor], dict]` (returns safetensors dict + per-group `config_groups` entries)
  - `export.exporter`: `ShardExporter(output_dir: Path, source_config: dict)` with `write_unit_shard(unit_name: str, tensors: dict[str, Tensor], meta: dict) -> Path`, `finalize(recipe: Recipe, topology: ModelTopology, passthrough_tensors: dict[str, Tensor] | None = None, warnings: list[str] | None = None) -> Path` (O(1) merges `model.safetensors.index.json`, `config.json["quantization_config"]`, `quantools_manifest.json`), `check_hotswap_compatibility(prev_manifest_path: Path, new_recipe: Recipe) -> None` (rejects Stage-0 `R1` changes on hot-swap!)
  - `export.validator`: `ValidationReport(ok: bool, errors: list[str], warnings: list[str])`, `validate_checkpoint(checkpoint_dir: Path) -> ValidationReport`
  - `qat/__init__.py`: `FakeQuantModule` & `QATExecutor` Protocol definitions sharing `Recipe` & `QuantizedUnitResult`

- [ ] **Step 1: Write failing tests in `tests/test_export_and_validator.py`**

```python
def test_int4_pack_unpack_roundtrip_and_mixed_config_groups(tmp_path):
    # Pack INT4 group-wise + INT8 channel-wise + FP8 + BF16 ignore + KV per-head + online Hadamard transform;
    # finalize checkpoint; assert validate_checkpoint(out_dir).ok is True and config_groups have distinct
    # compressed-tensors >= 0.9 formats (pack-quantized, int-quantized, float-quantized).
    ...

def test_hotswap_preserves_untouched_shards_and_rejects_stage0_r1_diff(tmp_path):
    # Review Focus #3: write 4 units, record mtime of unit_0..3 shards; hot-swap only unit_2;
    # assert unit_0, unit_1, unit_3 shard files were NOT rewritten, config_groups still cover all 4 units
    # without overlap, and attempting hot-swap with modified Stage-0 R1 raises ValueError.
    ...

def test_preserve_source_vs_upcast_bf16_on_block_fp8_ignore_layer(tiny_moe_fp8_dir, tmp_path):
    # Review Focus #4: ignore_mode="preserve_source" keeps weight_scale_inv in output shard;
    # ignore_mode="upcast_bf16" writes BF16 weight without stale weight_scale_inv.
    ...

def test_validator_catches_nan_bad_kv_shape_and_overlapping_groups(tmp_path):
    # Review Focus #5: inject NaN tensor, mismatched head k_scale shape, and overlapping config_groups;
    # assert validate_checkpoint returns ok=False with descriptive errors for each violation.
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_export_and_validator.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'quantools.export'`

- [ ] **Step 3: Implement `export/packer.py`, `export/exporter.py`, `export/validator.py`, and `qat/__init__.py`**

- `exporter.py`: Save each unit to `shards/unit_{safe_name}.safetensors` + `shards/unit_{safe_name}.meta.json`, then point `model.safetensors.index.json["weight_map"]` directly to `shards/unit_{safe_name}.safetensors` so finalization and hot-swap never copy untouched multi-GB weight shards. Write `quantization_config` with `quant_method: "compressed-tensors"`, per-group `format`, `kv_cache_scheme`, `quantools_transforms`, and `quantools_manifest.json` (recording Stage-0 `R1` hash for hot-swap compatibility checks and dead-expert warnings).
- `validator.py`: Check every shard in `weight_map` exists, zero NaN/Inf across all tensors, every KV scale shape matches its declared `strategy` (`tensor`/`head`/`channel`/`group`, and dynamic `token`/`block` have no conflicting static sequence tensor), every online `orthogonal` transform references an existing tensor key, and `config_groups` targets do not conflict.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_export_and_validator.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add src/quantools/export/ src/quantools/qat/ tests/test_export_and_validator.py
git commit -m "feat: add compressed-tensors shard exporter, hot-swap merger, validator, and QAT hooks"
```

---

### Task 7: Sensitivity Profiler, Adaptive Policy Engine, External Eval Feedback & 4-Chart Visualizer

**Files:**
- Create: `src/quantools/diagnostics/__init__.py`
- Create: `src/quantools/diagnostics/metrics.py`
- Create: `src/quantools/diagnostics/sensitivity.py`
- Create: `src/quantools/diagnostics/policy.py`
- Create: `src/quantools/diagnostics/visualizer.py`
- Test: `tests/test_diagnostics_policy_viz.py`

**Interfaces:**
- Consumes: `schema.recipe.*`, `schema.types.UnitMetrics`, `distributed.engine.LayerStreamingEngine`, `backends.native_rtn.fake_quantize_tensor`, `telemetry.profiler.StageProfiler`
- Produces:
  - `diagnostics.metrics`: `compute_mu_ratio(x: Tensor, eps: float = 1e-8) -> dict[str, float]` (`mu_ratio_max_mean`, `mu_ratio_p999_mean`, `kurtosis`), `compute_weight_error(w_fp: Tensor, w_q: Tensor) -> dict[str, float]` (`rel_l2`, `sqnr_db`), `compute_output_error(y_fp: Tensor, y_q: Tensor) -> dict[str, float]` (`mse`, `cosine`, `sqnr_db`), `compute_kl_and_ppl(logits_fp: Tensor, logits_q: Tensor, target_ids: Tensor) -> dict[str, float]` (`kl_div`, `ppl_fp`, `ppl_q`, `ppl_delta`)
  - `diagnostics.sensitivity`: `DiagnosticReport(unit_metrics: list[UnitMetrics], component_matrix: dict[str, dict[str, float]], topk_e2e: dict[str, dict[str, float]])`, `run_sensitivity_diagnosis(engine: LayerStreamingEngine, loader: LazyShardLoader | None, base_recipe: Recipe, calib_tokens: Tensor, top_k_e2e: int = 8) -> DiagnosticReport` (Stage 1a: 1-pass streaming forward metrics; Stage 1b: Top-$K$ exact leave-one-in fake-quant replay from cached hidden states to `lm_head`, zero backward pass!)
  - `diagnostics.policy`: `AnomalyDecision(unit_name: str, reason: str, anomaly_type: Literal["high_mu_ratio", "high_weight_err", "high_e2e_sensitivity", "eval_drop_fallback"], action_summary: str, override: OverrideRule)`, `generate_adaptive_recipe(base_recipe: Recipe, report: DiagnosticReport, mad_k: float = 3.0) -> tuple[Recipe, list[AnomalyDecision]]`, `apply_eval_feedback(current_recipe: Recipe, report: DiagnosticReport, eval_results: dict, round_idx: int) -> tuple[Recipe, list[str], list[AnomalyDecision]]` (returns updated recipe, list of hot-swap `changed_units`, and decisions; empty `changed_units` when all datasets pass `max_drop` gate)
  - `diagnostics.visualizer`: `render_diagnostic_charts(report: DiagnosticReport, decisions: list[AnomalyDecision], out_dir: Path, profiler_summary: dict | None = None, before_after_report: DiagnosticReport | None = None, eval_comparison: dict | None = None) -> dict[str, Path]` (writes 300 DPI PNGs + single-file interactive `report.html` covering all 4 spec charts with explicit anomaly callout arrows and remediation text)

- [ ] **Step 1: Write failing tests in `tests/test_diagnostics_policy_viz.py`**

```python
def test_metrics_epsilon_safe_on_zero_tensor_and_exact_kl():
    # Review Focus #5: zero tensor produces finite mu_ratio (no NaN/Inf);
    # identical logits produce kl_div == 0.0; perturbed logits produce kl_div > 0.0.
    ...

def test_sensitivity_and_policy_detects_outlier_lm_head_and_noisy_layer(tiny_moe_bf16_dir, tmp_path):
    # Inject a 50x outlier channel into lm_head input / weight and high-variance weights into layer 2;
    # run_sensitivity_diagnosis(..., top_k_e2e=3) -> generate_adaptive_recipe(...).
    # Assert lm_head gets rotation smoothing override (anomaly_type=="high_mu_ratio"),
    # layer 2 gets upgraded algorithm/precision, and saved recipe.yaml contains reason comments.
    ...

def test_external_eval_feedback_triggers_targeted_hotswap_only_on_drop():
    # Passing eval_results within max_drop returns changed_units == [];
    # Failing eval_results (gsm8k drop 0.03 > max_drop 0.015) promotes Top-N culprit units and returns changed_units.
    ...

def test_visualizer_outputs_4_png_charts_and_interactive_html_with_annotations(tmp_path):
    # Render charts with decisions, profiler_summary, before_after_report, eval_comparison.
    # Assert chart1..chart4 PNG files exist (> 5KB each) and report.html contains anomaly unit names & action badges.
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_diagnostics_policy_viz.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'quantools.diagnostics'`

- [ ] **Step 3: Implement `diagnostics/metrics.py`, `diagnostics/sensitivity.py`, `diagnostics/policy.py`, and `diagnostics/visualizer.py`**

- `sensitivity.py`: Stage 1a runs one streaming pass over `LayerUnit`s collecting FP reference hidden states + candidate fake-quant local error, weight error, and $\mu$-ratio per submodule (`q/k/v/o_proj`, `kv_cache`, `moe_router`, `shared_expert`, `routed_experts_p95`, `lm_head`). Stage 1b selects Top-$K$ units (always including `lm_head` and boundary layers 0 / $L-1$), replays from cached layer $l$ input with only layer $l$ fake-quantized to `lm_head` (parallelizable across ranks via `run_layer_parallel`), and records exact `kl_div` and `ppl_delta`.
- `visualizer.py`: Use `matplotlib` (`Agg` backend, 300 DPI) for static PNGs and `plotly.subplots` (`include_plotlyjs="cdn"` or embedded offline JS) for single-file `report.html`, annotating every `AnomalyDecision` directly on Chart 1 with arrow callouts (`{unit}: {metric} -> {action_summary}`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_diagnostics_policy_viz.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add src/quantools/diagnostics/ tests/test_diagnostics_policy_viz.py
git commit -m "feat: add forward sensitivity profiler, adaptive policy, eval feedback, and 4-chart visualizer"
```

---

### Task 8: End-to-End CLI (`diagnose`, `quantize`, `feedback`, `run`, `validate`) & Full Integration Tests

**Files:**
- Create: `src/quantools/cli.py`
- Modify: `pyproject.toml` (add `[project.scripts] quantools = "quantools.cli:main"`)
- Test: `tests/test_cli_e2e.py`

**Interfaces:**
- Consumes: all modules from Tasks 1–7
- Produces:
  - `cli.py`: `main(argv: list[str] | None = None) -> int` supporting subcommands:
    - `quantools diagnose --model <path> --base-scheme <preset|yaml> --calib-data <spec> --out <dir> [--storage rank0_scatter_gather|shared_posix] [--top-k-e2e 8]`
    - `quantools quantize --recipe <recipe.yaml> [--layers <comma_list>] [--cascade-downstream]`
    - `quantools feedback --run-dir <dir> --eval-results <json> [--auto-patch]`
    - `quantools run --auto --model <path> --config <yaml> [--eval-cmd <shell_cmd>]`
    - `quantools validate --checkpoint <dir>`

- [ ] **Step 1: Write failing tests in `tests/test_cli_e2e.py`**

```python
def test_cli_full_way_a_flow_diagnose_quantize_validate_feedback_hotswap(tiny_moe_bf16_dir, tmp_path):
    # 1. quantools diagnose -> creates recipe.yaml, metrics.json, report.html, 4 PNGs
    # 2. quantools quantize -> exports compressed-tensors checkpoint with shards/ + config.json + index
    # 3. quantools validate -> exits 0
    # 4. Write failing eval_results.json (gsm8k drop 0.04 > 0.015), run quantools feedback --auto-patch
    #    -> hot-swaps only Top-N anomalous units (untouched shards keep mtime), generates before/after chart,
    #    -> quantools validate exits 0.
    ...

def test_cli_block_fp8_and_native_fp4_inputs_with_run_auto(tiny_moe_fp8_dir, tiny_moe_fp4_dir, tmp_path):
    # Run `quantools run --auto` on both Block-FP8 and Native FP4 TinyMoE checkpoints;
    # verify MTP weights are passthrough-copied untouched, output validates cleanly, and profiler JSON exists.
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/pytest tests/test_cli_e2e.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'quantools.cli'`

- [ ] **Step 3: Implement `cli.py` and register console entry point in `pyproject.toml`**

Wire `argparse` subcommands cleanly to Tasks 1–7. Support built-in calibration presets (`synthetic` for CI/smoke tests, local JSONL/parquet text loader, and optional HuggingFace dataset loader). In `run --auto`, when `--eval-cmd` is provided, execute the external engine eval command after `quantize`, read its output JSON, and loop `feedback --auto-patch` up to `eval_gate.max_fallback_rounds`; when `--eval-cmd` is omitted, stop cleanly after `quantize` + `validate` and print the output checkpoint path ready for the inference engine team.

- [ ] **Step 4: Run full test suite to verify everything passes**

Run: `.venv/bin/pytest tests/ -v`
Expected: PASS (all tests across all 8 test modules pass, 0 failures)

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml src/quantools/cli.py tests/test_cli_e2e.py
git commit -m "feat: add QuanTools CLI subcommands and end-to-end integration tests"
```
