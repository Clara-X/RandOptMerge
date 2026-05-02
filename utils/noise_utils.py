"""Deterministic parameter-noise utilities for RandOpt."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Dict, Optional

import torch


VALID_NOISE_SHAPES = {"dense", "low_rank"}
VALID_SEED_POLICIES = {"legacy", "paramwise"}
VALID_NOISE_TARGETS = {"all", "2d"}


@dataclass(frozen=True)
class NoiseSpec:
    noise_shape: str = "dense"
    rank: Optional[int] = None
    noise_target: str = "all"
    noise_seed_policy: str = "legacy"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "noise_shape": self.noise_shape,
            "noise_rank": self.rank,
            "noise_target": self.noise_target,
            "noise_seed_policy": self.noise_seed_policy,
        }


def normalize_noise_spec(noise_spec: Any = None, default_target: str = "all") -> NoiseSpec:
    """Return a validated noise spec.

    ``None`` intentionally maps to dense/legacy/all so old worker RPC calls keep
    the exact perturbation surface they had before this module existed.
    """
    if isinstance(noise_spec, NoiseSpec):
        spec = noise_spec
    elif noise_spec is None:
        spec = NoiseSpec(noise_target=default_target)
    elif isinstance(noise_spec, str):
        spec = NoiseSpec(noise_shape=noise_spec, noise_target=default_target)
    elif isinstance(noise_spec, dict):
        shape = noise_spec.get("noise_shape", noise_spec.get("shape", "dense"))
        rank = noise_spec.get("noise_rank", noise_spec.get("rank"))
        target = noise_spec.get("noise_target", noise_spec.get("target", default_target))
        seed_policy = noise_spec.get(
            "noise_seed_policy",
            noise_spec.get("seed_policy", "legacy"),
        )
        spec = NoiseSpec(
            noise_shape=str(shape),
            rank=None if rank in (None, "", "none", "None") else int(rank),
            noise_target=str(target),
            noise_seed_policy=str(seed_policy),
        )
    else:
        raise TypeError(f"Unsupported noise spec type: {type(noise_spec)!r}")

    if spec.noise_shape not in VALID_NOISE_SHAPES:
        raise ValueError(f"Unknown noise_shape={spec.noise_shape!r}; expected {sorted(VALID_NOISE_SHAPES)}")
    if spec.noise_seed_policy not in VALID_SEED_POLICIES:
        raise ValueError(
            f"Unknown noise_seed_policy={spec.noise_seed_policy!r}; "
            f"expected {sorted(VALID_SEED_POLICIES)}"
        )
    if spec.noise_target not in VALID_NOISE_TARGETS:
        raise ValueError(f"Unknown noise_target={spec.noise_target!r}; expected {sorted(VALID_NOISE_TARGETS)}")
    if spec.noise_shape == "low_rank" and (spec.rank is None or spec.rank <= 0):
        raise ValueError("low_rank noise requires a positive rank")

    return spec


def noise_spec_to_dict(noise_spec: Any = None, default_target: str = "all") -> Dict[str, Any]:
    return normalize_noise_spec(noise_spec, default_target=default_target).to_dict()


def noise_config_key(noise_spec: Any = None, default_target: str = "all") -> str:
    spec = normalize_noise_spec(noise_spec, default_target=default_target)
    if spec.noise_shape == "low_rank":
        return f"{spec.noise_shape}:r{spec.rank}:{spec.noise_target}:{spec.noise_seed_policy}"
    return f"{spec.noise_shape}:{spec.noise_target}:{spec.noise_seed_policy}"


def should_perturb_tensor(tensor: torch.Tensor, noise_spec: Any = None, default_target: str = "all") -> bool:
    spec = normalize_noise_spec(noise_spec, default_target=default_target)
    if spec.noise_target == "2d" and tensor.ndim != 2:
        return False
    if spec.noise_shape == "low_rank" and tensor.ndim != 2:
        return False
    return True


def _stable_param_seed(seed: int, param_name: str, spec: NoiseSpec) -> int:
    if spec.noise_seed_policy == "legacy":
        return int(seed)

    payload = f"{int(seed)}:{param_name}:{spec.noise_shape}:{spec.rank}:{spec.noise_target}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False) % (2**63 - 1)


def _make_generator(device: torch.device, seed: int) -> torch.Generator:
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    return gen


def generate_noise_like(
    param_name: str,
    param: torch.Tensor,
    seed: int,
    noise_spec: Any = None,
    default_target: str = "all",
) -> Optional[torch.Tensor]:
    """Generate deterministic noise for one parameter, or ``None`` if skipped."""
    spec = normalize_noise_spec(noise_spec, default_target=default_target)
    if not should_perturb_tensor(param, spec):
        return None

    gen = _make_generator(param.device, _stable_param_seed(seed, param_name, spec))
    if spec.noise_shape == "dense":
        return torch.randn(param.shape, dtype=param.dtype, device=param.device, generator=gen)

    rows, cols = param.shape
    rank = min(int(spec.rank), rows, cols)
    left = torch.randn((rows, rank), dtype=torch.float32, device=param.device, generator=gen)
    right = torch.randn((rank, cols), dtype=torch.float32, device=param.device, generator=gen)
    noise = left.matmul(right).div_(math.sqrt(rank))
    del left, right
    return noise.to(dtype=param.dtype)


def add_noise_to_parameter(
    param_name: str,
    param: torch.Tensor,
    seed: int,
    scale: float,
    noise_spec: Any = None,
    negate: bool = False,
    default_target: str = "all",
) -> bool:
    """Add scaled deterministic noise to a parameter in-place.

    Returns True when a perturbation was applied and False when the spec skips
    the parameter.
    """
    noise = generate_noise_like(param_name, param, seed, noise_spec, default_target=default_target)
    if noise is None:
        return False
    sign = -1.0 if negate else 1.0
    param.data.add_(sign * float(scale) * noise)
    del noise
    return True
