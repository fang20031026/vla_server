"""Serve a trained policy via a WebSocket inference server."""

import dataclasses
import logging
import socket

import tyro

from src.serving.policy import Policy, create_trained_policy
from src.serving.websocket_policy_asynchronous import WebsocketPolicyServerAsynchronous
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
    # Sender-side (robot A): path to the exported QFAE encoder. When set, the policy
    # is wrapped so that each inference also emits compressed external-view latents
    # for the peer robot. Empty (default) = receiver mode, no encoder is loaded.
    encoder_checkpoint: str = ""


def create_policy(args: Args) -> Policy:
    """Create a policy from the given arguments."""
    return create_trained_policy(
        args.checkpoint,
        attn_implementation=args.attn_implementation,
        torch_dtype=args.torch_dtype,
        # Sender 必须先挂载 encoder callback，再整体 warm-up；否则只会编译
        # 原生 pi05 分支，第一帧才触发 encoder 与可能的 torch.compile 重编译。
        warm_up_model=not bool(args.encoder_checkpoint),
        cfg_beta=args.cfg_beta,
        denoise_num_steps=args.denoise_num_steps,
        rtc_delay=args.rtc_delay,
        control_freq=args.control_freq,
        metadata={"dataset_name": args.dataset_name},
    )


def main(args: Args) -> None:
    """Main entry point for serve_policy script."""
    policy = create_policy(args)

    # Sender mode (robot A): wrap with the parallel QFAE encoder branch.
    # Receiver mode (robot B) leaves encoder_checkpoint empty and is unaffected.
    if args.encoder_checkpoint:
        from src.serving.policy_with_encoder import PolicyWithEncoder

        logging.info("Sender mode: loading QFAE encoder from %s", args.encoder_checkpoint)
        policy = PolicyWithEncoder(policy, args.encoder_checkpoint)
        policy.warm_up()
    else:
        logging.info("Receiver mode: no QFAE encoder")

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
        # Sender mode: output_qfae_latents=True when encoder is loaded
        output_qfae_latents = bool(args.encoder_checkpoint)
        server = WebsocketPolicyServerAsynchronous(
            policy=policy,
            host="0.0.0.0",
            port=args.port,
            use_rtc=args.rtc_delay > 0,
            use_qfae_latents=args.use_qfae_latents,
            output_qfae_latents=output_qfae_latents,
            qfae_max_uses=args.qfae_max_uses,
            qfae_stats_every=args.qfae_stats_every,
            qfae_log_each_inference=args.qfae_log_each_inference,
        )

    server.serve_forever()


if __name__ == "__main__":
    setup_logging(level="info")
    main(tyro.cli(Args))
