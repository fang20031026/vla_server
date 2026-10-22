"""Serve a trained policy via a WebSocket inference server."""

import dataclasses
import json
import logging
import socket
from pathlib import Path

import tyro

from src.serving.policy import Policy, create_trained_policy
from src.serving.qfae_encoder_config import resolve_encoder_layout
from src.serving.websocket_policy_asynchronous import (
    BufferConfig,
    WebsocketPolicyServerAsynchronous,
)
from src.serving.websocket_policy_synchronous import WebsocketPolicyServerSynchronous
from src.utils.logging import setup_logging


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""
    checkpoint: str  # Path to model checkpoint
    port: int = 8000  # Port to serve the policy on
    attn_implementation: str = "flash_attention_2"  # Attention implementation
    torch_dtype: str = "bfloat16"  # Torch dtype: bfloat16 or float32
    dataset_name: str = "astribot"  # Dataset name for metadata
    cfg_beta: float = 1.0  # Classifier-Free Guidance beta
    denoise_num_steps: int = 10  # Number of denoising steps for flow matching inference
    rtc_delay: int = 0  # RTC delay for action prefix
    control_freq: float = 30.0  # Control frequency in Hz for dynamic execute_steps
    server_type: str = "async"  # Server type: sync for blocking inference, async for smooth inference
    use_qfae_latents: bool = False  # Relay external-view latents to the model (pi05_qfae only; async server)
    qfae_max_uses: int = 2  # Maximum B inferences allowed to consume one latent generation
    qfae_stats_every: int = 100  # Print aggregate QFAE stats every N inferences; 0 disables
    qfae_log_each_inference: bool = True  # Print one compact QFAE line per B inference
    # Sender-side: self-contained SigLIP+QFAE export. When set, an
    # independent latest-only pipeline emits local visual latents for the peer. Empty (default) = receiver mode, no encoder is loaded.
    encoder_checkpoint: str = ""
    encoder_device: str = "cuda"  # Device for the independent SigLIP+QFAE pipeline
    qfae_num_latents_fallback: int = 48  # Used only if config files do not expose QFAE shape
    qfae_latent_dim_fallback: int = 1152  # Used only if config files do not expose QFAE shape
    base_disp_max_uses: int = 10  # Maximum reuse count for peer base_displacement (XY meters, raw)


def create_policy(args: Args) -> Policy:
    """Create a policy from the given arguments."""
    return create_trained_policy(
        args.checkpoint,
        attn_implementation=args.attn_implementation,
        torch_dtype=args.torch_dtype,
        # Action and visual encoding are independent pipelines. Warm Pi0.5 here;
        # the standalone visual encoder is warmed separately below.
        warm_up_model=True,
        cfg_beta=args.cfg_beta,
        denoise_num_steps=args.denoise_num_steps,
        rtc_delay=args.rtc_delay,
        control_freq=args.control_freq,
        metadata={"dataset_name": args.dataset_name},
    )


def _parse_num_query_tokens(value: object) -> int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, list) and value:
        try:
            return sum(int(item) for item in value)
        except (TypeError, ValueError):
            return None
    return None


def _read_qfae_shape_from_config(config_path: Path) -> tuple[int, int] | None:
    if not config_path.is_file():
        return None

    try:
        config = json.loads(config_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        logging.warning("Could not read QFAE shape from %s: %s", config_path, exc)
        return None

    if config.get("export_type") == "qfae_visual_encoder" or "required_cameras" in config:
        return resolve_encoder_layout(config).latent_shape

    candidates = [
        config,
        config.get("latent_encoder_kwargs", {})
        if isinstance(config.get("latent_encoder_kwargs"), dict)
        else {},
    ]
    for candidate in candidates:
        num_latents = _parse_num_query_tokens(candidate.get("num_query_tokens"))
        latent_dim = candidate.get("latent_dim")
        if num_latents is not None and latent_dim is not None:
            return num_latents, int(latent_dim)
    return None


def resolve_qfae_latents_size(args: Args) -> tuple[int, int]:
    """Resolve QFAE latent shape from configs, then fall back to script defaults."""
    config_paths = []
    if args.encoder_checkpoint:
        config_paths.append(Path(args.encoder_checkpoint) / "config.json")
    config_paths.append(Path(args.checkpoint) / "config.json")

    for config_path in config_paths:
        shape = _read_qfae_shape_from_config(config_path)
        if shape is not None:
            logging.info("Resolved QFAE latent shape from %s: %s", config_path, shape)
            return shape

    shape = (
        int(args.qfae_num_latents_fallback),
        int(args.qfae_latent_dim_fallback),
    )
    logging.warning(
        "Could not resolve QFAE latent shape from checkpoint configs; "
        "using fallback shape %s",
        shape,
    )
    return shape


def main(args: Args) -> None:
    """Main entry point for serve_policy script."""
    policy = create_policy(args)

    visual_encoder = None
    if args.encoder_checkpoint:
        if args.server_type != "async":
            raise ValueError(
                "Independent QFAE visual encoding requires --server-type=async"
            )
        from src.serving.qfae_visual_encoder import (
            IndependentQfaeVisualEncoder,
        )

        logging.info(
            "Loading independent QFAE visual encoder from %s",
            args.encoder_checkpoint,
        )
        visual_encoder = IndependentQfaeVisualEncoder(
            args.encoder_checkpoint,
            processor=policy._processor,
            device=args.encoder_device,
        )
        visual_encoder.warm_up()
    else:
        logging.info("Local QFAE visual encoding disabled")

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)

    if args.server_type not in ("sync", "async"):
        raise ValueError(
            f"Invalid server_type: {args.server_type}. Must be 'sync' or 'async'."
        )

    logging.info(
        "Creating %s server (host: %s, ip: %s)", args.server_type, hostname, local_ip
    )

    if args.server_type == "sync":
        server = WebsocketPolicyServerSynchronous(
            policy=policy,
            host="0.0.0.0",
            port=args.port,
            metadata=policy.metadata,
        )
    else:
        qfae_latents_size = resolve_qfae_latents_size(args)
        server = WebsocketPolicyServerAsynchronous(
            policy=policy,
            host="0.0.0.0",
            port=args.port,
            buffer_config=BufferConfig(qfae_latents_size=qfae_latents_size),
            use_rtc=args.rtc_delay > 0,
            use_qfae_latents=args.use_qfae_latents,
            visual_encoder=visual_encoder,
            qfae_max_uses=args.qfae_max_uses,
            qfae_stats_every=args.qfae_stats_every,
            qfae_log_each_inference=args.qfae_log_each_inference,
            base_disp_max_uses=args.base_disp_max_uses,
        )

    server.serve_forever()


if __name__ == "__main__":
    setup_logging(level="info")
    main(tyro.cli(Args))
