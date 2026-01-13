"""Predefined delta_timestamps transform functions for data augmentation."""

import random
from typing import Callable

# Type alias for transform function
TransformFunc = Callable[[list[float]], list[float]]

# Predefined delta_timestamps transform functions registry
DELTA_TIMESTAMPS_TRANS_REGISTRY: dict[str, TransformFunc] = {}


def register_transform(name: str):
    """Decorator to register a transform function."""
    def decorator(func: TransformFunc) -> TransformFunc:
        DELTA_TIMESTAMPS_TRANS_REGISTRY[name] = func
        return func
    return decorator


def get_delta_timestamps_trans(name: str) -> TransformFunc:
    """Get transform function by name from registry."""
    if name not in DELTA_TIMESTAMPS_TRANS_REGISTRY:
        raise ValueError(f"Unknown delta_timestamps_trans function: {name}. "
                        f"Available: {list(DELTA_TIMESTAMPS_TRANS_REGISTRY.keys())}")
    return DELTA_TIMESTAMPS_TRANS_REGISTRY[name]


# ============ Predefined transform functions ============

@register_transform("identity")
def identity(ts: list[float]) -> list[float]:
    """No transformation, return as-is."""
    return ts


@register_transform("random_perturbation")
def random_perturbation(ts: list[float]) -> list[float]:
    """Add random perturbation to each timestamp."""
    return [t + random.uniform(-0.05, 0.05) for t in ts]


@register_transform("random_power_scale")
def random_power_scale(ts: list[float]) -> list[float]:
    """Scale each timestamp by 2^random(2~7)."""
    exp = random.randint(2, 7)
    scale = 2 ** exp
    return [t * scale for t in ts]
