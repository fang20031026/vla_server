"""Independent image-to-latent pipeline for sender/duplex inference modes."""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.serving.qfae_encoder_config import resolve_encoder_layout

logger = logging.getLogger(__name__)


class IndependentQfaeVisualEncoder:
    """Owns a frozen SigLIP tower and QFAE encoder, independent of Pi0.5."""

    def __init__(
        self,
        export_dir: str | Path,
        processor: Any,
        device: str = "cuda",
    ) -> None:
        self.export_dir = Path(export_dir)
        self.device = torch.device(device)
        self.model = self._load_model(self.export_dir, self.device)
        self.layout = resolve_encoder_layout(
            json.loads((self.export_dir / "config.json").read_text())
        )
        self.required_cameras = self.layout.cameras
        self.latent_shape = self.layout.latent_shape

        images_mapping = dict(processor.key_mapping["images"])
        missing = [name for name in self.required_cameras if name not in images_mapping]
        if missing:
            raise ValueError(
                f"QFAE export requires cameras {missing}, but processor mapping is "
                f"{sorted(images_mapping)}"
            )
        self._dataset_keys = [images_mapping[name] for name in self.required_cameras]
        self._image_transform = processor.create_image_transform(
            images_mapping={
                name: images_mapping[name] for name in self.required_cameras
            },
            image_resolution=processor.image_resolution,
            image_augmentation={},
            phase="eval",
            rescale_to_minus_one_one=True,
        )

        if self.device.type != "cuda":
            raise ValueError(
                "IndependentQfaeVisualEncoder requires CUDA for parallel streams; "
                f"got {self.device}"
            )
        self._stream = torch.cuda.Stream(device=self.device)
        logger.info(
            "Loaded independent QFAE visual encoder from %s on %s; "
            "cameras=%s tokens=%s",
            self.export_dir,
            self.device,
            self.required_cameras,
            self.layout.tokens_per_camera,
        )

    @staticmethod
    def _load_model(export_dir: Path, device: torch.device):
        inference_file = export_dir / "qfae_encoder_inference.py"
        if not inference_file.is_file():
            raise FileNotFoundError(f"Missing {inference_file}")
        module_name = f"_qfae_visual_encoder_{abs(hash(export_dir.resolve()))}"
        spec = importlib.util.spec_from_file_location(module_name, inference_file)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot import QFAE inference module from {inference_file}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        loader = getattr(module, "load_exported_visual_encoder", None)
        if not callable(loader):
            raise RuntimeError(
                f"{inference_file} is a legacy feature-only export; regenerate it "
                "from the joint checkpoint"
            )
        return loader(export_dir, device=device)

    def _prepare_images(self, images: dict[str, np.ndarray]) -> list[torch.Tensor]:
        sample = {key: images[key] for key in self._dataset_keys}
        sample = self._image_transform(sample)
        return [sample[key].unsqueeze(0) for key in self._dataset_keys]

    @torch.inference_mode()
    def _encode_camera_tensors(self, camera_tensors: list[torch.Tensor]) -> torch.Tensor:
        if self.layout.shared_single_encoder:
            # Treat views as batch items so both SigLIP and the single exported
            # QueryEncoder run once, with no mixing between camera features.
            batch_size = camera_tensors[0].shape[0]
            latents = self.model([torch.cat(camera_tensors, dim=0)])
            return torch.cat(latents.split(batch_size, dim=0), dim=1)
        return self.model(camera_tensors)

    @torch.inference_mode()
    def encode(self, images: dict[str, np.ndarray]) -> tuple[np.ndarray, float]:
        """Return ``(latents float32, GPU milliseconds)`` for one observation."""
        cpu_camera_tensors = self._prepare_images(images)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        with torch.cuda.device(self.device):
            with torch.cuda.stream(self._stream):
                camera_tensors = [
                    tensor.to(self.device, non_blocking=True)
                    for tensor in cpu_camera_tensors
                ]
                start.record(self._stream)
                # Pi0.5 deliberately keeps patch embeddings and layer norms in
                # FP32 while the bulk of SigLIP is BF16. The original policy
                # forward supplies autocast around that mixed-dtype graph; this
                # independent worker must provide the same execution context.
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    latents = self._encode_camera_tensors(camera_tensors)
                end.record(self._stream)
                result = latents.squeeze(0).to(
                    device="cpu", dtype=torch.float32, non_blocking=True
                )
            self._stream.synchronize()
        gpu_ms = float(start.elapsed_time(end))
        return result.numpy(), gpu_ms

    def warm_up(self, iterations: int = 3) -> None:
        """Warm the independent tower and QueryEncoders before serving traffic."""
        images = {}
        for name, key in zip(self.required_cameras, self._dataset_keys, strict=True):
            height, width = self._image_resolution(name)
            images[key] = np.zeros((3, height, width), dtype=np.float32)
        for _ in range(iterations):
            latents, _ = self.encode(images)
            if latents.shape != self.latent_shape:
                raise RuntimeError(f"Unexpected QFAE warm-up shape: {latents.shape}")
        logger.info("Independent QFAE visual encoder warm-up complete")

    def _image_resolution(self, camera_name: str) -> tuple[int, int]:
        config = self.model.vision_tower.config
        size = getattr(config, "image_size", 224)
        if isinstance(size, (list, tuple)):
            return int(size[0]), int(size[1])
        return int(size), int(size)
