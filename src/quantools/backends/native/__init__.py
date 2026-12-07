from __future__ import annotations

from quantools.backends.registry import DEFAULT_REGISTRY, BackendEntry, BackendRegistry

NATIVE_BACKENDS: dict[str, BackendEntry] = {}


def register_native_backend(
    name: str,
    backend_cls: BackendEntry,
    registry: BackendRegistry | None = None,
) -> None:
    """Register a custom SM80 native fast-path backend (e.g. native_gptq) in the target registry."""
    NATIVE_BACKENDS[name] = backend_cls
    target = DEFAULT_REGISTRY if registry is None else registry
    target.register(name, backend_cls)


def list_native_backends() -> list[str]:
    """List registered custom SM80 native fast-path backend names."""
    return sorted(NATIVE_BACKENDS.keys())


__all__ = ["NATIVE_BACKENDS", "list_native_backends", "register_native_backend"]
