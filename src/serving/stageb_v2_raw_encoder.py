"""Send current head-camera SigLIP patch tokens without query compression."""
from __future__ import annotations

from contextlib import nullcontext
import json
import time
from types import SimpleNamespace

import numpy as np
import torch
from accelerate import init_empty_weights
from transformers import PaliGemmaConfig, SiglipVisionModel

from src.serving.stageb_v2_checkpoint import assign_weights, is_raw_sender, load_component, read_config


class StageBV2RawEncoder:
    requires_prompt = False
    required_cameras = ("head",)

    def __init__(self, checkpoint, processor, device="cuda"):
        root, config = read_config(checkpoint)
        if not is_raw_sender(config):
            raise ValueError("StageBV2RawEncoder requires a raw sender checkpoint")
        cfg = SimpleNamespace(**config["sender_config"])
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Raw v2 sender supports CPU or CUDA")

        vision = PaliGemmaConfig().vision_config
        vision._attn_implementation = "eager"
        vision.intermediate_size = cfg.vision_intermediate_size
        vision.projection_dim = cfg.vision_projection_dim
        vision.projector_hidden_act = "gelu_fast"
        full_tokens = (vision.image_size // vision.patch_size) ** 2
        self.feature_slice = cfg.visual_compression_remove_image_padding
        start, end = self.feature_slice if self.feature_slice is not None else (0, full_tokens)
        if not 0 <= start < end <= full_tokens:
            raise ValueError(f"Raw token slice must lie within {full_tokens} SigLIP tokens")
        self.latent_shape = (end - start, vision.hidden_size)
        declared_tokens = cfg.num_query_tokens
        if isinstance(declared_tokens, list):
            declared_tokens = declared_tokens[0]
        if (declared_tokens, cfg.latent_dim) != self.latent_shape:
            raise ValueError(
                f"Raw sender declares {(declared_tokens, cfg.latent_dim)} but SigLIP "
                f"and token slice produce {self.latent_shape}"
            )

        sender_processor = json.loads((root / "sender_assets/processor/processor_config.json").read_text())
        if list(sender_processor["key_mapping"]["images"]) != ["head"]:
            raise ValueError("Raw sender processor must map only the head camera")
        if tuple(sender_processor["image_resolution"]["head"]) != (vision.image_size, vision.image_size):
            raise ValueError("Raw sender image resolution must match the SigLIP tower")
        self._head_key = processor.key_mapping["images"]["head"]
        self._image_transform = processor.create_image_transform(
            images_mapping={"head": self._head_key},
            image_resolution=sender_processor["image_resolution"],
            image_augmentation={}, phase="eval", rescale_to_minus_one_one=True,
        )
        with init_empty_weights():
            self.vision_tower = SiglipVisionModel(vision)
        assign_weights(
            self.vision_tower, load_component(root, "sender.feature_extractor.vit.")
        ).to(self.device)
        self._stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None

    @torch.inference_mode()
    def encode(self, images):
        sample = self._image_transform({self._head_key: images[self._head_key]})
        image = sample[self._head_key].unsqueeze(0).to(self.device)
        if not torch.isfinite(image).all():
            raise ValueError("Nonfinite head image")
        cuda = self.device.type == "cuda"
        if cuda:
            caller_stream = torch.cuda.current_stream(self.device)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        started = time.perf_counter()
        with torch.cuda.stream(self._stream) if cuda else nullcontext():
            if cuda:
                self._stream.wait_stream(caller_stream)
                start.record(self._stream)
            with torch.autocast("cuda", dtype=torch.bfloat16) if cuda else nullcontext():
                dtype = self.vision_tower.vision_model.embeddings.patch_embedding.weight.dtype
                tokens = self.vision_tower(pixel_values=image.to(dtype=dtype)).last_hidden_state
                if self.feature_slice is not None:
                    tokens = tokens[:, self.feature_slice[0]:self.feature_slice[1]]
            if cuda:
                end.record(self._stream)
            result = tokens.squeeze(0).float().cpu().numpy()
        if cuda:
            self._stream.synchronize()
        elapsed_ms = float(start.elapsed_time(end)) if cuda else (time.perf_counter() - started) * 1000
        if result.shape != self.latent_shape or not np.isfinite(result).all():
            raise ValueError(f"Invalid raw sender output: expected {self.latent_shape}, got {result.shape}")
        return result, elapsed_ms

    def warm_up(self, iterations=3):
        size = self.vision_tower.config.image_size
        images = {self._head_key: np.zeros((3, size, size), dtype=np.float32)}
        for _ in range(iterations):
            self.encode(images)
