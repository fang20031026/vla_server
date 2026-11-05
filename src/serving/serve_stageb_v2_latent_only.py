"""Encode incoming Stage-B v2 observations and broadcast latents only."""
from __future__ import annotations

import asyncio
import dataclasses
import logging
from typing import Any

import numpy as np
import tyro
import websockets.asyncio.server
import websockets.exceptions

from src.models.vla.pi05.processor_pi05 import Pi05Processor
from src.serving import msgpack_numpy
from src.serving.policy import _DEFAULT_KEY_MAPPING
from src.serving.stageb_v2_checkpoint import read_config
from src.serving.stageb_v2_encoder_factory import create_sender, encode_sender
from src.utils.logging import setup_logging

module_logger = logging.getLogger(__name__)


@dataclasses.dataclass
class Args:
    checkpoint: str
    port: int = 9011
    encoder_device: str = "cuda:0"
    warm_up: bool = True


def create_encoder(args: Args):
    root, _ = read_config(args.checkpoint)
    processor = Pi05Processor.from_pretrained(
        str(root / "receiver_assets"), phase="eval", key_mapping=_DEFAULT_KEY_MAPPING
    )

    encoder = create_sender(root, processor, args.encoder_device)
    module_logger.info(
        "Loaded %s for cameras %s; latent shape=%s",
        type(encoder).__name__, encoder.required_cameras, encoder.latent_shape,
    )
    if args.warm_up:
        encoder.warm_up()
    return encoder


class LatentOnlyServer:
    def __init__(self, encoder: Any, host: str = "0.0.0.0", port: int = 9011):
        self.encoder = encoder
        self.host = host
        self.port = port
        self.latent_receivers: set[Any] = set()
        self.latent_generation = 0
        self.encode_lock = asyncio.Lock()
        self.packer = msgpack_numpy.Packer()
        self.image_keys = {
            "head": "cam_high",
            "left_wrist": "cam_left_wrist",
            "right_wrist": "cam_right_wrist",
        }

    async def serve_forever(self) -> None:
        async with websockets.asyncio.server.serve(
            self.handle_connection,
            self.host,
            self.port,
            compression=None,
            max_size=None,
        ) as server:
            module_logger.info("Latent-only WebSocket server listening on %s:%s", self.host, self.port)
            await server.serve_forever()

    async def handle_connection(self, websocket: Any) -> None:
        try:
            role_message = msgpack_numpy.unpackb(await websocket.recv())
            role = role_message.get("role") if isinstance(role_message, dict) else None
            if role == "sender":
                await self.handle_sender(websocket)
            elif role == "latent_receiver":
                self.latent_receivers.add(websocket)
                module_logger.info("Registered latent_receiver from %s", websocket.remote_address)
                await websocket.wait_closed()
            elif role == "receiver":
                module_logger.info("Connected action receiver will receive no actions")
                await websocket.wait_closed()
            else:
                module_logger.warning("Unknown client role %r", role)
        except websockets.exceptions.ConnectionClosed:
            pass
        except Exception:
            module_logger.exception("WebSocket client handler failed")
        finally:
            self.latent_receivers.discard(websocket)

    async def handle_sender(self, websocket: Any) -> None:
        module_logger.info("Registered observation sender from %s", websocket.remote_address)
        while True:
            try:
                obs = msgpack_numpy.unpackb(await websocket.recv())
                if not isinstance(obs, dict):
                    raise TypeError("Observation must be a dictionary")
                if obs.get("reset") == 1:
                    continue

                images = obs.get("images")
                if not isinstance(images, dict):
                    images = obs
                encoder_images = {}
                for camera in self.encoder.required_cameras:
                    source_key = self.image_keys.get(camera)
                    encoder_key = getattr(self.encoder, "_camera_keys", {}).get(camera)
                    if encoder_key is None and camera == "head":
                        encoder_key = getattr(self.encoder, "_head_key", None)
                    if source_key is None or encoder_key is None or source_key not in images:
                        raise ValueError(f"Missing observation image for camera {camera!r}")
                    encoder_images[encoder_key] = images[source_key]
                prompt = obs.get("prompt")

                async with self.encode_lock:
                    latents, encode_ms = await asyncio.to_thread(
                        encode_sender, self.encoder, encoder_images, prompt
                    )
                    self.latent_generation += 1
                    generation = self.latent_generation
                response = {
                    "type": "qfae_latent",
                    "latent_generation": generation,
                    "source_obs_timestamp": obs.get("obs_timestamp"),
                    "obs_timestamp": obs.get("obs_timestamp"),
                    "qfae_latents": np.asarray(latents, dtype=np.float32),
                    "state": obs.get("state"),
                }
                packed = self.packer.pack(response)
                disconnected = []
                for receiver in tuple(self.latent_receivers):
                    try:
                        await receiver.send(packed)
                    except websockets.exceptions.ConnectionClosed:
                        disconnected.append(receiver)
                for receiver in disconnected:
                    self.latent_receivers.discard(receiver)
                module_logger.info(
                    "Encoded latent generation=%d obs_timestamp=%s in %.2f ms; receivers=%d",
                    generation, obs.get("obs_timestamp"), encode_ms,
                    len(self.latent_receivers),
                )
            except websockets.exceptions.ConnectionClosed:
                module_logger.info("Observation sender disconnected")
                return
            except Exception:
                module_logger.exception("Failed to encode observation; continuing sender stream")


def main(args: Args) -> None:
    encoder = create_encoder(args)
    asyncio.run(LatentOnlyServer(encoder, port=args.port).serve_forever())


if __name__ == "__main__":
    setup_logging(level="info")
    main(tyro.cli(Args))
