"""Dedicated duplex deployment entrypoint for pi05_share_vision_v2 checkpoints."""
from __future__ import annotations

import dataclasses
import logging

import torch
import tyro

from src.models.vla.pi05.processor_pi05 import Pi05Processor
from src.serving.policy import Policy, _DEFAULT_KEY_MAPPING
from src.serving.stageb_v2_checkpoint import load_receiver, read_config
from src.serving.stageb_v2_encoder_factory import create_sender
from src.serving.websocket_policy_asynchronous import BufferConfig, WebsocketPolicyServerAsynchronous
from src.utils.logging import setup_logging


@dataclasses.dataclass
class Args:
    checkpoint: str
    port: int = 8000
    device: str = "cuda:0"
    encoder_device: str = "cuda:0"
    dataset_name: str = "astribot"
    attn_implementation: str = "eager"
    denoise_num_steps: int = 5
    qfae_max_uses: int = 2
    qfae_stats_every: int = 100
    qfae_log_each_inference: bool = True
    warm_up: bool = True


def create_components(args):
    root, config = read_config(args.checkpoint)
    processor = Pi05Processor.from_pretrained(
        str(root / "receiver_assets"), phase="eval", key_mapping=_DEFAULT_KEY_MAPPING,
    )
    model = load_receiver(root, config, args.device, args.attn_implementation)

    encoder = create_sender(root, processor, args.encoder_device)
    logging.info("Using %s with cameras: %s; sender language branch: %s", type(encoder).__name__,
                 encoder.required_cameras, "on" if encoder.requires_prompt else "off")

    policy = Policy(model, processor, denoise_num_steps=args.denoise_num_steps,
        rtc_delay=0, metadata={"dataset_name": args.dataset_name,
                            "model_type": config["model_type"],
                            "qfae_latents_size": list(encoder.latent_shape)})

    if args.warm_up:
        encoder.warm_up()
        # Warm the real latent-bearing prefix, without invoking paired training transforms.
        observation = processor.generate_mock_observation()
        for camera, key in processor.key_mapping["images"].items():
            observation[key] = observation.pop(camera)
        observation["qfae_latents"] = torch.zeros(encoder.latent_shape).numpy()
        policy.infer(observation)

    logging.info("Loaded v2 receiver and sender directly from %s; latent shape=%s; action layout=%s",
                 root, encoder.latent_shape, processor.action_valid_dim)
    return policy, encoder


def main(args):
    policy, encoder = create_components(args)
    server = WebsocketPolicyServerAsynchronous(
        policy=policy, host="0.0.0.0", port=args.port,
        buffer_config=BufferConfig(qfae_latents_size=encoder.latent_shape),
        use_rtc=False, use_qfae_latents=True, visual_encoder=encoder,
        qfae_max_uses=args.qfae_max_uses, qfae_stats_every=args.qfae_stats_every,
        qfae_log_each_inference=args.qfae_log_each_inference,
    )
    server.serve_forever()


if __name__ == "__main__":
    setup_logging(level="info")
    main(tyro.cli(Args))
