"""Resolve policy-facing camera layout from an exported QFAE config."""

from dataclasses import dataclass
from typing import Any


CAMERA_ORDER = ("head", "left_wrist", "right_wrist")


@dataclass(frozen=True)
class QfaeEncoderLayout:
    cameras: tuple[str, ...]
    tokens_per_camera: tuple[int, ...]
    shared_single_encoder: bool
    latent_dim: int

    @property
    def latent_shape(self) -> tuple[int, int]:
        return sum(self.tokens_per_camera), self.latent_dim


def resolve_encoder_layout(config: dict[str, Any]) -> QfaeEncoderLayout:
    tokens = config["num_query_tokens"]
    if not isinstance(tokens, list) or not tokens or any(
        not isinstance(n, int) or isinstance(n, bool) or n <= 0 for n in tokens
    ):
        raise ValueError("Encoder num_query_tokens must be a nonempty list of positive integers")
    shared = bool(config.get("shared_across_external_views", False)) and len(tokens) == 1
    mode = config.get("prefix_latent_camera_mode")
    if shared and mode == "all":
        # Shared exports carry one set of weights, even when all three views
        # belong in the policy prefix. Older exports label that set as head.
        cameras = CAMERA_ORDER
    elif shared and mode == "head":
        cameras = CAMERA_ORDER[:1]
    else:
        cameras = tuple(config.get("required_cameras", CAMERA_ORDER[:len(tokens)]))
    if not cameras or len(set(cameras)) != len(cameras) or any(
        camera not in CAMERA_ORDER for camera in cameras
    ):
        raise ValueError(f"Unsupported QFAE camera layout: {cameras}")
    if not shared and len(cameras) != len(tokens):
        raise ValueError("required_cameras must match per-camera num_query_tokens")
    latent_dim = int(config["latent_dim"])
    if latent_dim <= 0:
        raise ValueError("Encoder latent_dim must be positive")
    return QfaeEncoderLayout(
        cameras, tuple(tokens * len(cameras) if shared else tokens), shared, latent_dim
    )
