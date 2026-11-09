"""Current-frame sender, language-conditioned when the checkpoint has a language branch."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import torch
from accelerate import init_empty_weights
from transformers import AutoTokenizer, PaliGemmaConfig, SiglipTextConfig, SiglipTextModel, SiglipVisionModel

from src.serving.qfae_encoder_config import QfaeEncoderLayout
from src.serving.stageb_v2_checkpoint import assign_weights, load_component, read_config, uses_language
from src.serving.stageb_v2_layers import QueryEncoder


class StageBV2Encoder:
    def __init__(self, checkpoint, processor, device="cuda"):
        root, config = read_config(checkpoint)
        cfg = SimpleNamespace(**config["sender_config"])
        # Vision-only senders never read the prompt; the dispatcher keys off this.
        self.requires_prompt = uses_language(root, config)
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("The independent v2 sender requires a CUDA device")
        self.latent_shape = (cfg.num_query_tokens[0], cfg.latent_dim)
        self.layout = QfaeEncoderLayout(("head",), (self.latent_shape[0],), False, cfg.latent_dim)
        self.required_cameras = self.layout.cameras
        self.allow_truncation = cfg.allow_prompt_truncation
        self.feature_slice = cfg.visual_compression_remove_image_padding
        vision = PaliGemmaConfig().vision_config
        vision._attn_implementation = "eager"
        vision.intermediate_size = cfg.vision_intermediate_size
        vision.projection_dim = cfg.vision_projection_dim
        vision.projector_hidden_act = "gelu_fast"
        language_dim = None
        if self.requires_prompt:
            text_path = root / "sender_text"
            text_config = SiglipTextConfig.from_pretrained(text_path, local_files_only=True)
            self.tokenizer = AutoTokenizer.from_pretrained(text_path, local_files_only=True)
            self.max_length = text_config.max_position_embeddings
            language_dim = text_config.hidden_size
        with init_empty_weights():
            self.vision_tower = SiglipVisionModel(vision)
            self.encoder = QueryEncoder(vision.hidden_size, cfg.num_query_tokens[0], cfg, language_dim)
            components = [(self.vision_tower, "sender.feature_extractor.vit."),
                          (self.encoder, "sender.encoders.0.")]
            if self.requires_prompt:
                self.text_model = SiglipTextModel(text_config).text_model
                components.append((self.text_model, "sender.text_encoder.text_model."))
        for model, prefix in components:
            assign_weights(model, load_component(root, prefix)).to(self.device)
        sender_processor = json.loads((root / "sender_assets/processor/processor_config.json").read_text())
        if list(sender_processor["key_mapping"]["images"]) != ["head"]:
            raise ValueError("Sender processor must map only the head camera")
        self._head_key = processor.key_mapping["images"]["head"]
        self._image_transform = processor.create_image_transform(
            images_mapping={"head": self._head_key},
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
        sample = self._image_transform({self._head_key: images[self._head_key]})
        image = sample[self._head_key].unsqueeze(0).to(self.device)
        if not torch.isfinite(image).all():
            raise ValueError("Nonfinite head image")
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        caller_stream = torch.cuda.current_stream(self.device)
        with torch.cuda.device(self.device), torch.cuda.stream(self._stream):
            # Image upload happened on the caller stream; establish its dependency.
            self._stream.wait_stream(caller_stream)
            start.record(self._stream)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                text, text_mask = self._text_features(prompt) if self.requires_prompt else (None, None)
                dtype = self.vision_tower.vision_model.embeddings.patch_embedding.weight.dtype
                features = self.vision_tower(pixel_values=image.to(dtype=dtype)).last_hidden_state
                if self.feature_slice is not None:
                    features = features[:, self.feature_slice[0]:self.feature_slice[1]]
                # Training supplies zero offsets for current-frame tokens.
                latents = self.encoder(features, language_feats=text,
                    language_padding_mask=text_mask,
                    token_time_offsets=torch.zeros(features.shape[1], device=self.device))
            end.record(self._stream)
            result = latents.squeeze(0).float().cpu().numpy()
        self._stream.synchronize()
        if result.shape != self.latent_shape or not np.isfinite(result).all():
            raise ValueError("Invalid v2 sender output")
        return result, float(start.elapsed_time(end))

    def warm_up(self, iterations=3):
        size = self.vision_tower.config.image_size
        images = {self._head_key: np.zeros((3, size, size), dtype=np.float32)}
        for _ in range(iterations):
            self.encode(images, "Warm up" if self.requires_prompt else None)
        self.clear_prompt_cache()
