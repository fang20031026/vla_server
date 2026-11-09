"""Multi-camera sender for Stage-B v2 inference, language-conditioned when the checkpoint has a language branch."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import torch
from accelerate import init_empty_weights
from transformers import AutoTokenizer, PaliGemmaConfig, SiglipTextConfig, SiglipTextModel, SiglipVisionModel

from src.serving.stageb_v2_checkpoint import assign_weights, load_component, read_config, uses_language
from src.serving.stageb_v2_layers import QueryEncoder


class StageBV2EncoderMultiCam:
    """Multi-camera encoder supporting 1-3 cameras (head, left_wrist, right_wrist)."""

    def __init__(self, checkpoint, processor, device="cuda"):
        root, config = read_config(checkpoint)
        cfg = SimpleNamespace(**config["sender_config"])
        # Vision-only senders never read the prompt; the dispatcher keys off this.
        self.requires_prompt = uses_language(root, config)
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("The independent v2 sender requires a CUDA device")

        # Multi-camera configuration
        self.num_cameras = cfg.visual_compression_num_cameras
        self.camera_names = cfg.visual_compression_camera_names
        self.num_query_tokens = cfg.num_query_tokens

        if len(self.camera_names) != self.num_cameras:
            raise ValueError(f"camera_names length ({len(self.camera_names)}) != num_cameras ({self.num_cameras})")
        if len(self.num_query_tokens) != self.num_cameras:
            raise ValueError(f"num_query_tokens length ({len(self.num_query_tokens)}) != num_cameras ({self.num_cameras})")

        # Total latent shape: sum of all camera tokens
        total_tokens = sum(self.num_query_tokens)
        self.latent_shape = (total_tokens, cfg.latent_dim)
        self.required_cameras = tuple(self.camera_names)

        self.allow_truncation = cfg.allow_prompt_truncation
        self.feature_slice = cfg.visual_compression_remove_image_padding

        # Vision tower configuration
        vision = PaliGemmaConfig().vision_config
        vision._attn_implementation = "eager"
        vision.intermediate_size = cfg.vision_intermediate_size
        vision.projection_dim = cfg.vision_projection_dim
        vision.projector_hidden_act = "gelu_fast"

        # Text model configuration (language branch only)
        language_dim = None
        if self.requires_prompt:
            text_path = root / "sender_text"
            text_config = SiglipTextConfig.from_pretrained(text_path, local_files_only=True)
            self.tokenizer = AutoTokenizer.from_pretrained(text_path, local_files_only=True)
            self.max_length = text_config.max_position_embeddings
            language_dim = text_config.hidden_size

        # Initialize models
        with init_empty_weights():
            self.vision_tower = SiglipVisionModel(vision)
            if self.requires_prompt:
                self.text_model = SiglipTextModel(text_config).text_model
            # Create one encoder per camera
            self.encoders = torch.nn.ModuleList([
                QueryEncoder(vision.hidden_size, num_tokens, cfg, language_dim)
                for num_tokens in self.num_query_tokens
            ])

        # Load weights
        assign_weights(self.vision_tower, load_component(root, "sender.feature_extractor.vit.")).to(self.device)
        if self.requires_prompt:
            assign_weights(self.text_model, load_component(root, "sender.text_encoder.text_model.")).to(self.device)

        for idx, encoder in enumerate(self.encoders):
            prefix = f"sender.encoders.{idx}."
            assign_weights(encoder, load_component(root, prefix)).to(self.device)

        # Validate sender processor
        sender_processor = json.loads((root / "sender_assets/processor/processor_config.json").read_text())
        sender_cameras = list(sender_processor["key_mapping"]["images"])
        if sender_cameras != self.camera_names:
            raise ValueError(f"Sender processor cameras {sender_cameras} != config cameras {self.camera_names}")

        # Map camera names to processor keys
        self._camera_keys = {}
        for camera in self.camera_names:
            self._camera_keys[camera] = processor.key_mapping["images"][camera]

        # Create image transforms for each camera
        self._image_transform = processor.create_image_transform(
            images_mapping={cam: self._camera_keys[cam] for cam in self.camera_names},
            image_resolution=sender_processor["image_resolution"],
            image_augmentation={}, phase="eval", rescale_to_minus_one_one=True,
        )

        self._stream = torch.cuda.Stream(device=self.device)
        self.clear_prompt_cache()

    def clear_prompt_cache(self):
        self._cached_prompt = None
        self._cached_text = None

    def _text_features(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("v2 sender requires the local robot's nonempty prompt")
        if prompt != self._cached_prompt:
            ids = self.tokenizer([prompt], padding=False, truncation=False)["input_ids"]
            if not self.allow_truncation and len(ids[0]) > self.max_length:
                raise ValueError(f"Sender prompt exceeds {self.max_length} text tokens; use a training-compatible prompt")
            tokens = self.tokenizer([prompt], padding="max_length", truncation=True,
                max_length=self.max_length, return_attention_mask=True, return_tensors="pt")
            inputs = {key: tokens[key].to(self.device) for key in ("input_ids", "attention_mask")}
            features = self.text_model(**inputs).last_hidden_state
            self._cached_text = (features, ~inputs["attention_mask"].bool())
            self._cached_prompt = prompt
        return self._cached_text

    @torch.inference_mode()
    def encode(self, images, prompt=None):
        # Validate all required cameras are present
        for camera in self.camera_names:
            key = self._camera_keys[camera]
            if key not in images:
                raise ValueError(f"Missing required camera: {camera} (key: {key})")

        # Transform all camera images
        sample = self._image_transform({self._camera_keys[cam]: images[self._camera_keys[cam]]
                                       for cam in self.camera_names})

        # Prepare image tensors
        camera_images = []
        for camera in self.camera_names:
            key = self._camera_keys[camera]
            image = sample[key].unsqueeze(0).to(self.device)
            if not torch.isfinite(image).all():
                raise ValueError(f"Nonfinite {camera} image")
            camera_images.append(image)

        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        caller_stream = torch.cuda.current_stream(self.device)

        with torch.cuda.device(self.device), torch.cuda.stream(self._stream):
            # Image upload happened on the caller stream; establish its dependency.
            self._stream.wait_stream(caller_stream)
            start.record(self._stream)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                text, text_mask = self._text_features(prompt) if self.requires_prompt else (None, None)
                dtype = self.vision_tower.vision_model.embeddings.patch_embedding.weight.dtype

                # Encode each camera
                latents_per_camera = []
                for idx, (camera, image) in enumerate(zip(self.camera_names, camera_images)):
                    # Extract visual features
                    features = self.vision_tower(pixel_values=image.to(dtype=dtype)).last_hidden_state
                    if self.feature_slice is not None:
                        features = features[:, self.feature_slice[0]:self.feature_slice[1]]

                    # Training supplies zero offsets for current-frame tokens.
                    latents = self.encoders[idx](
                        features,
                        language_feats=text,
                        language_padding_mask=text_mask,
                        token_time_offsets=torch.zeros(features.shape[1], device=self.device)
                    )
                    latents_per_camera.append(latents)

                # Concatenate latents from all cameras
                combined_latents = torch.cat(latents_per_camera, dim=1)

            end.record(self._stream)
            result = combined_latents.squeeze(0).float().cpu().numpy()

        self._stream.synchronize()

        if result.shape != self.latent_shape or not np.isfinite(result).all():
            raise ValueError(f"Invalid v2 sender output: expected {self.latent_shape}, got {result.shape}")

        return result, float(start.elapsed_time(end))

    def warm_up(self, iterations=3):
        size = self.vision_tower.config.image_size
        images = {self._camera_keys[cam]: np.zeros((3, size, size), dtype=np.float32)
                 for cam in self.camera_names}
        for _ in range(iterations):
            self.encode(images, "Warm up" if self.requires_prompt else None)
        self.clear_prompt_cache()
