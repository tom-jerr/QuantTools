from __future__ import annotations

import os

import torch
import torch.distributed as dist

from quantools.schema.types import DistContext


def _select_device(local_rank: int, backend: str, has_cuda: bool) -> torch.device:
    if has_cuda and backend != "gloo":
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        return device
    return torch.device("cpu")


def init_dist_context(backend: str | None = None) -> DistContext:
    """Initialize or inspect distributed context from torchrun environment variables."""
    has_cuda = torch.cuda.is_available() and torch.cuda.device_count() > 0

    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        chosen_backend = backend if backend is not None else str(dist.get_backend())
        local_rank_env = os.environ.get("LOCAL_RANK")
        local_rank = (
            int(local_rank_env)
            if local_rank_env is not None
            else (rank % torch.cuda.device_count() if has_cuda else rank)
        )
        device = _select_device(local_rank, chosen_backend, has_cuda)
        return DistContext(
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            device=device,
            backend=chosen_backend,
            is_distributed=world_size > 1,
        )

    chosen_backend = backend or ("nccl" if has_cuda else "gloo")
    rank_env = os.environ.get("RANK")
    world_env = os.environ.get("WORLD_SIZE")
    local_rank_env = os.environ.get("LOCAL_RANK")

    world_size = int(world_env) if world_env is not None else 1
    rank = int(rank_env) if rank_env is not None else 0
    is_distributed = rank_env is not None and world_env is not None and world_size > 1

    if is_distributed:
        local_rank = (
            int(local_rank_env)
            if local_rank_env is not None
            else (rank % torch.cuda.device_count() if has_cuda else rank)
        )
        device = _select_device(local_rank, chosen_backend, has_cuda)
        dist.init_process_group(backend=chosen_backend)
        return DistContext(
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            device=device,
            backend=chosen_backend,
            is_distributed=True,
        )

    local_rank = int(local_rank_env) if local_rank_env is not None else 0
    device = _select_device(local_rank, chosen_backend, has_cuda)
    return DistContext(
        rank=0,
        world_size=1,
        local_rank=local_rank,
        device=device,
        backend=chosen_backend,
        is_distributed=False,
    )
