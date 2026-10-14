#!/usr/bin/env python3
"""Serve the exported SigLIP+QFAE encoder over WebSocket without loading Pi0.5."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np
import websockets

from src.serving import msgpack_numpy
from src.serving.qfae_visual_encoder import IndependentQfaeVisualEncoder
from src.serving.qfae_encoder_config import resolve_encoder_layout
from src.utils.BaseProcessor import BaseProcessor
from src.utils.logging import setup_logging


logger = logging.getLogger(__name__)

_CAMERA_KEYS = {
    "head": "cam_high",
    "left_wrist": "cam_left_wrist",
    "right_wrist": "cam_right_wrist",
}
_IMAGE_SHAPE = (3, 224, 224)


class _EncoderImageProcessor:
    """Only the image-transform surface required by the visual encoder."""

    def __init__(self, export_dir: Path) -> None:
        config = json.loads((export_dir / "config.json").read_text())
        required = resolve_encoder_layout(config).cameras
        unknown = [name for name in required if name not in _CAMERA_KEYS]
        if unknown:
            raise ValueError(f"Unsupported required cameras in export: {unknown}")

        image_size = config["vision_config"].get("image_size", 224)
        if isinstance(image_size, (list, tuple)):
            height, width = int(image_size[0]), int(image_size[1])
        else:
            height = width = int(image_size)
        if (height, width) != _IMAGE_SHAPE[1:]:
            raise ValueError(
                f"Encoder expects image size {(height, width)}, "
                f"but serving protocol uses {_IMAGE_SHAPE[1:]}"
            )

        self.key_mapping = {
            "images": {name: _CAMERA_KEYS[name] for name in required}
        }
        self.image_resolution = {name: (height, width) for name in required}

    def create_image_transform(self, **kwargs):
        return BaseProcessor.create_image_transform(**kwargs)


class EncoderOnlyWebsocketServer:
    """Latest-only observation input and independent latent broadcast."""

    def __init__(
        self,
        encoder: IndependentQfaeVisualEncoder,
        *,
        host: str,
        port: int,
    ) -> None:
        self._encoder = encoder
        self._host = host
        self._port = port
        self._condition = threading.Condition()
        self._latest: tuple[float, dict[str, np.ndarray]] | None = None
        self._generation = 0
        self._latent_receivers: set[Any] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._results: asyncio.Queue[dict[str, Any]] | None = None

    async def serve_forever(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._results = asyncio.Queue(maxsize=1)
        threading.Thread(
            target=self._encoder_loop,
            name="qfae-encoder",
            daemon=True,
        ).start()
        asyncio.create_task(self._broadcast_loop())

        server = await websockets.serve(
            self._handle_connection,
            self._host,
            self._port,
            compression=None,
            max_size=100 * 1024 * 1024,
            max_queue=10,
        )
        logger.info(
            "Encoder-only WebSocket server listening on %s:%s",
            self._host,
            self._port,
        )
        await server.wait_closed()

    async def _handle_connection(self, websocket: Any) -> None:
        try:
            initial = await websocket.recv()
            if not isinstance(initial, bytes):
                raise ValueError("Role handshake must be a binary msgpack message")
            role = msgpack_numpy.unpackb(initial).get("role")
            if role == "sender":
                await self._handle_sender(websocket)
            elif role == "latent_receiver":
                await self._handle_latent_receiver(websocket)
            else:
                logger.warning("Unknown encoder-only client role: %s", role)
        except websockets.ConnectionClosed:
            pass
        except Exception:
            logger.exception("Encoder-only WebSocket connection failed")
        finally:
            self._latent_receivers.discard(websocket)

    async def _handle_sender(self, websocket: Any) -> None:
        logger.info("Encoder sender connected")
        async for raw in websocket:
            if not isinstance(raw, bytes):
                logger.warning("Ignoring non-binary observation")
                continue
            try:
                observation = msgpack_numpy.unpackb(raw)
                snapshot = self._parse_observation(observation)
            except Exception:
                logger.exception("Ignoring malformed encoder observation")
                continue
            with self._condition:
                self._latest = snapshot
                self._condition.notify()
        logger.info("Encoder sender disconnected")

    async def _handle_latent_receiver(self, websocket: Any) -> None:
        self._latent_receivers.add(websocket)
        logger.info("Latent receiver connected")
        await websocket.wait_closed()
        logger.info("Latent receiver disconnected")

    @staticmethod
    def _parse_observation(
        observation: dict[str, Any],
    ) -> tuple[float, dict[str, np.ndarray]]:
        timestamp = float(observation["obs_timestamp"])
        if not np.isfinite(timestamp):
            raise ValueError(f"Invalid obs_timestamp: {timestamp}")

        raw_images = observation["images"]
        images: dict[str, np.ndarray] = {}
        for key in _CAMERA_KEYS.values():
            image = np.ascontiguousarray(raw_images[key], dtype=np.float32)
            if image.shape != _IMAGE_SHAPE:
                raise ValueError(
                    f"{key} shape is {image.shape}, expected {_IMAGE_SHAPE}"
                )
            if not np.isfinite(image).all():
                raise ValueError(f"{key} contains NaN or Inf")
            images[key] = image
        return timestamp, images

    def _encoder_loop(self) -> None:
        last_timestamp: float | None = None
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._latest is not None
                    and self._latest[0] != last_timestamp
                )
                timestamp, images = self._latest
            last_timestamp = timestamp

            try:
                latents, gpu_ms = self._encoder.encode(images)
            except Exception:
                logger.exception(
                    "Encoder inference failed for obs_timestamp=%s",
                    timestamp,
                )
                continue

            self._generation += 1
            result = {
                "type": "qfae_latent",
                "latent_generation": self._generation,
                "source_obs_timestamp": timestamp,
                "qfae_latents": np.asarray(latents, dtype=np.float32),
            }
            logger.info("[LATENT] %.2f ms", gpu_ms)
            assert self._loop is not None
            self._loop.call_soon_threadsafe(self._publish_latest, result)

    def _publish_latest(self, result: dict[str, Any]) -> None:
        assert self._results is not None
        if self._results.full():
            self._results.get_nowait()
        self._results.put_nowait(result)

    async def _broadcast_loop(self) -> None:
        assert self._results is not None
        while True:
            result = await self._results.get()
            packed = msgpack_numpy.packb(result)
            disconnected = []
            for receiver in list(self._latent_receivers):
                try:
                    await receiver.send(packed)
                except Exception:
                    disconnected.append(receiver)
            for receiver in disconnected:
                self._latent_receivers.discard(receiver)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--warmup-iterations", type=int, default=3)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    export_dir = args.encoder_checkpoint.resolve()
    for filename in (
        "config.json",
        "model.safetensors",
        "vision_tower.safetensors",
        "qfae_encoder_inference.py",
    ):
        if not (export_dir / filename).is_file():
            raise FileNotFoundError(
                f"Missing encoder artifact: {export_dir / filename}"
            )

    processor = _EncoderImageProcessor(export_dir)
    encoder = IndependentQfaeVisualEncoder(
        export_dir,
        processor=processor,
        device=args.device,
    )
    encoder.warm_up(iterations=args.warmup_iterations)

    server = EncoderOnlyWebsocketServer(
        encoder,
        host=args.host,
        port=args.port,
    )
    asyncio.run(server.serve_forever())
    return 0


if __name__ == "__main__":
    setup_logging(level="info")
    raise SystemExit(main())
