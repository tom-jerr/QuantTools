from __future__ import annotations

import os
import tempfile
import threading
from pathlib import Path
from typing import Literal

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from quantools.schema.types import ActivationBatch

CacheMode = Literal["gpu_stream", "shm", "disk"]


def _sanitize_unit_name(unit_name: str) -> str:
    return unit_name.replace("/", "_").replace("\\", "_")


class ActivationCache:
    """Offloads per-unit ActivationBatch tensors to host RAM, /dev/shm, or disk."""

    def __init__(
        self,
        mode: CacheMode,
        cache_dir: Path | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        if mode not in ("gpu_stream", "shm", "disk"):
            raise ValueError(f"Unsupported activation cache mode: {mode!r}")
        self.mode = mode
        self.dtype = dtype
        self._ram: dict[str, ActivationBatch] = {}
        self._dir: Path | None = None

        if mode in ("shm", "disk"):
            if cache_dir is not None:
                self._dir = Path(cache_dir)
                self._dir.mkdir(parents=True, exist_ok=True)
            elif mode == "shm" and Path("/dev/shm").is_dir() and os.access("/dev/shm", os.W_OK):
                self._dir = Path(tempfile.mkdtemp(prefix="quantools_shm_", dir="/dev/shm"))
            else:
                self._dir = Path(tempfile.mkdtemp(prefix=f"quantools_{mode}_"))

    def _unit_path(self, unit_name: str) -> Path:
        assert self._dir is not None
        return self._dir / f"{_sanitize_unit_name(unit_name)}.safetensors"

    def _cast_hidden(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.is_floating_point() and tensor.dtype != self.dtype:
            return tensor.to(self.dtype)
        return tensor

    def _to_host(self, tensor: torch.Tensor, pin: bool = False) -> torch.Tensor:
        out = tensor.detach().to("cpu", non_blocking=(tensor.device.type == "cuda")).contiguous()
        if tensor.device.type == "cpu":
            out = out.clone()
        if pin and torch.cuda.is_available():
            out = out.pin_memory()
        return out

    def _to_device(self, tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
        if tensor.device == device:
            return tensor.clone()
        return tensor.to(device, non_blocking=(device.type == "cuda"))

    def __contains__(self, unit_name: str) -> bool:
        if self.mode == "gpu_stream":
            return unit_name in self._ram
        return self._unit_path(unit_name).exists()

    def put(self, unit_name: str, batch: ActivationBatch) -> None:
        """Store an ActivationBatch in the configured cache tier."""
        hidden = self._cast_hidden(batch.hidden_states)
        if self.mode == "gpu_stream":
            pin = torch.cuda.is_available()
            self._ram[unit_name] = ActivationBatch(
                hidden_states=self._to_host(hidden, pin=pin),
                attention_mask=(
                    self._to_host(batch.attention_mask, pin=pin)
                    if batch.attention_mask is not None
                    else None
                ),
                position_ids=(
                    self._to_host(batch.position_ids, pin=pin)
                    if batch.position_ids is not None
                    else None
                ),
                router_indices=(
                    {k: self._to_host(v, pin=pin) for k, v in batch.router_indices.items()}
                    if batch.router_indices is not None
                    else None
                ),
            )
            return

        payload: dict[str, torch.Tensor] = {
            "hidden_states": hidden.detach().cpu().contiguous(),
        }
        if batch.attention_mask is not None:
            payload["attention_mask"] = batch.attention_mask.detach().cpu().contiguous()
        if batch.position_ids is not None:
            payload["position_ids"] = batch.position_ids.detach().cpu().contiguous()
        if batch.router_indices is not None:
            for eid, idx_t in batch.router_indices.items():
                payload[f"router_index.{eid}"] = idx_t.detach().cpu().contiguous()

        meta = {"has_router_indices": "1" if batch.router_indices is not None else "0"}
        out_path = self._unit_path(unit_name)
        tmp_path = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        save_file(payload, tmp_path, metadata=meta)
        os.replace(tmp_path, out_path)

    def get(self, unit_name: str, device: torch.device) -> ActivationBatch:
        """Retrieve a cached ActivationBatch moved onto the target device."""
        if self.mode == "gpu_stream":
            cached = self._ram.get(unit_name)
            if cached is None:
                raise KeyError(f"Cached activation not found for unit {unit_name!r}")
            return ActivationBatch(
                hidden_states=self._to_device(cached.hidden_states, device),
                attention_mask=(
                    self._to_device(cached.attention_mask, device)
                    if cached.attention_mask is not None
                    else None
                ),
                position_ids=(
                    self._to_device(cached.position_ids, device)
                    if cached.position_ids is not None
                    else None
                ),
                router_indices=(
                    {k: self._to_device(v, device) for k, v in cached.router_indices.items()}
                    if cached.router_indices is not None
                    else None
                ),
            )

        path = self._unit_path(unit_name)
        if not path.exists():
            raise KeyError(f"Cached activation not found for unit {unit_name!r}")

        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            keys = set(f.keys())
            hidden = self._to_device(f.get_tensor("hidden_states"), device)
            attn_mask = (
                self._to_device(f.get_tensor("attention_mask"), device)
                if "attention_mask" in keys
                else None
            )
            pos_ids = (
                self._to_device(f.get_tensor("position_ids"), device)
                if "position_ids" in keys
                else None
            )
            router_indices: dict[int, torch.Tensor] | None = None
            if meta.get("has_router_indices") == "1":
                router_indices = {
                    int(k[len("router_index.") :]): self._to_device(f.get_tensor(k), device)
                    for k in sorted(keys)
                    if k.startswith("router_index.")
                }

        return ActivationBatch(
            hidden_states=hidden,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            router_indices=router_indices,
        )

    def evict(self, unit_name: str) -> None:
        """Remove a unit's cached activations if present."""
        if self.mode == "gpu_stream":
            self._ram.pop(unit_name, None)
            return
        self._unit_path(unit_name).unlink(missing_ok=True)
