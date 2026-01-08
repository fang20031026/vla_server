import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import PaliGemmaForConditionalGeneration, PreTrainedModel
from transformers.modeling_outputs import ModelOutput
from transformers.models.auto import CONFIG_MAPPING

from .configuration_pi0fast import Pi0FastConfig

module_logger = logging.getLogger(__name__)


@dataclass
class PI0Fast_VLAOutput(ModelOutput):
    """Output class for Pi0Fast Vision-Language-Action model.

    Args:
        loss: The training loss (AR cross entropy).
        logits: Optional logits output for debugging.
        extra_metrics: Dictionary containing additional metrics for logging.
    """

    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    extra_metrics: Optional[Dict[str, torch.FloatTensor]] = None


class PaliGemmaModel(nn.Module):
    """Simplified PaliGemma wrapper for pure AR training.

    Unlike PaliGemmaWithExpertModel in pi05, this does not include:
    - Gemma Expert model (dual-stream architecture)
    - adaRMS conditioning
    - Knowledge Insulating attention
    """

    def __init__(
        self,
        vlm_config,
        precision: Literal["bfloat16", "float32"] = "bfloat16",
    ):
        super().__init__()

        vlm_config_hf = CONFIG_MAPPING["paligemma"]()
        vlm_config_hf._vocab_size = 257152  # noqa: SLF001
        vlm_config_hf.image_token_index = 257152
        vlm_config_hf.text_config.hidden_size = vlm_config.width
        vlm_config_hf.text_config.intermediate_size = vlm_config.mlp_dim
        vlm_config_hf.text_config.num_attention_heads = vlm_config.num_heads
        vlm_config_hf.text_config.head_dim = vlm_config.head_dim
        vlm_config_hf.text_config.num_hidden_layers = vlm_config.depth
        vlm_config_hf.text_config.num_key_value_heads = vlm_config.num_kv_heads
        vlm_config_hf.text_config.hidden_activation = "gelu_pytorch_tanh"
        vlm_config_hf.text_config.torch_dtype = "bfloat16"
        vlm_config_hf.text_config.vocab_size = 257152
        vlm_config_hf.text_config.use_adarms = False  # No adaRMS for pure AR
        vlm_config_hf.text_config.adarms_cond_dim = None
        vlm_config_hf.vision_config._attn_implementation = vlm_config.attn_implementation
        vlm_config_hf.vision_config.intermediate_size = 4304
        vlm_config_hf.vision_config.projection_dim = 2048
        vlm_config_hf.vision_config.projector_hidden_act = "gelu_fast"
        vlm_config_hf.vision_config.torch_dtype = "bfloat16"

        self.paligemma = PaliGemmaForConditionalGeneration(config=vlm_config_hf)
        self.to_bfloat16_for_selected_params(precision)

    def to_bfloat16_for_selected_params(self, precision: Literal["bfloat16", "float32"] = "bfloat16"):
        if precision == "float32":
            self.to(dtype=torch.float32)
            return

        # precision == "bfloat16"
        self.to(dtype=torch.bfloat16)

        params_to_keep_float32 = [
            "vision_tower.vision_model.embeddings.patch_embedding.weight",
            "vision_tower.vision_model.embeddings.patch_embedding.bias",
            "vision_tower.vision_model.embeddings.position_embedding.weight",
            "input_layernorm",
            "post_attention_layernorm",
            "model.norm",
        ]

        for name, param in self.named_parameters():
            if any(selector in name for selector in params_to_keep_float32):
                param.data = param.data.to(dtype=torch.float32)

    def embed_image(self, image: torch.Tensor):
        return self.paligemma.model.get_image_features(image)

    def embed_language_tokens(self, tokens: torch.Tensor):
        return self.paligemma.language_model.embed_tokens(tokens)

    @property
    def lm_head(self):
        return self.paligemma.lm_head

    @property
    def language_model(self):
        return self.paligemma.language_model


def make_att_2d_masks(pad_masks, att_masks):
    """Create 2D attention masks from padding and attention type masks.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs.

    Args:
        pad_masks: bool[B, N] true if its part of the input, false if padding.
        att_masks: int32[B, N] mask that's 1 for causal attention, 0 for full attention.
    """
    if att_masks.ndim != 2:
        raise ValueError(att_masks.ndim)
    if pad_masks.ndim != 2:
        raise ValueError(pad_masks.ndim)

    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks


class Pi0FastModel(PreTrainedModel):
    """Pi0Fast: Pure autoregressive VLA model.

    This model only uses AR (autoregressive) training to predict action tokens.
    Unlike Pi05, it does not use:
    - Flow Matching (FM) for continuous action prediction
    - Gemma Expert (dual-stream architecture)
    - CFG (Classifier-Free Guidance)
    - KI (Knowledge Insulating) attention
    """

    config_class = Pi0FastConfig
    supports_gradient_checkpointing = True

    _supports_flash_attn_2 = True
    _supports_sdpa = True
    _can_compile_fullgraph = True
    _supports_flex_attn = True
    _supports_attention_backend = True

    def __init__(self, config: Pi0FastConfig):
        super().__init__(config)
        self.config = config

        # Only PaliGemma, no Gemma Expert
        self.paligemma_model = PaliGemmaModel(
            config.paligemma_config,
            precision=config.dtype,
        )

        torch.set_float32_matmul_precision("high")

        self.gradient_checkpointing = False

        msg = (
            "transformers_replace is not installed correctly. Please install it with "
            "`pip install transformers==4.53.2` and "
            "`cp -r third_parts/transformers_replace/* your_conda_env/lib/python3.11/site-packages/transformers/`."
        )
        try:
            from transformers.models.siglip import check

            if not check.check_whether_transformers_replace_is_installed_correctly():
                raise ValueError(msg)
        except ImportError:
            raise ValueError(msg) from None

        self.post_init()

    def _apply_checkpoint(self, func, *args, **kwargs):
        """Helper method to apply gradient checkpointing if enabled."""
        if self.gradient_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(func, *args, use_reentrant=False, preserve_rng_state=False, **kwargs)
        return func(*args, **kwargs)

    def _prepare_attention_masks_4d(self, att_2d_masks):
        """Helper method to prepare 4D attention masks for transformer."""
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        return torch.where(att_2d_masks_4d, 0.0, -2.3819763e38)

    def embed_prefix(
        self,
        images: List[torch.Tensor],
        img_masks: List[torch.BoolTensor],
        lang_tokens: torch.Tensor,
        lang_masks: torch.BoolTensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed images and language tokens (prompt + action_tokens).

        Args:
            images: List of image tensors
            img_masks: List of image mask tensors
            lang_tokens: Token ids (prompt + action_tokens if training)
            lang_masks: Attention mask for language tokens

        Returns:
            embs: Concatenated embeddings
            pad_masks: Padding masks
            att_masks: Attention type masks (0=full, 1=causal)
        """
        embs = []
        pad_masks = []
        att_masks = []

        # Process images
        for img, img_mask in zip(images, img_masks, strict=True):

            def image_embed_func(img):
                return self.paligemma_model.embed_image(img)

            img_emb = self._apply_checkpoint(image_embed_func, img)

            # Remove image padding (black borders) if configured
            if self.config.remove_image_padding is not None:
                start, end = self.config.remove_image_padding
                img_emb = img_emb[:, start:end]

            bsize, num_img_embs = img_emb.shape[:2]

            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))

            # Image tokens use full attention (att_mask=0)
            att_masks += [0] * num_img_embs

        # Process language tokens (prompt + action_tokens)
        def lang_embed_func(lang_tokens):
            lang_emb = self.paligemma_model.embed_language_tokens(lang_tokens)
            lang_emb_dim = lang_emb.shape[-1]
            return lang_emb * math.sqrt(lang_emb_dim)

        lang_emb = self._apply_checkpoint(lang_embed_func, lang_tokens)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)

        # Language tokens initially use full attention, action tokens use causal
        # This will be updated in forward() based on labels
        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)

        bsize = pad_masks.shape[0]
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks

    def forward(
        self,
        images: List[torch.Tensor],
        image_masks: List[torch.BoolTensor],
        input_ids: torch.Tensor,
        attention_mask: torch.BoolTensor,
        labels: Optional[torch.Tensor] = None,
    ) -> PI0Fast_VLAOutput:
        """Forward pass for pure AR training.

        Args:
            images: List of image tensors
            image_masks: List of image masks
            input_ids: Token ids (prompt + action_tokens)
            attention_mask: Attention mask for input_ids
            labels: Labels for AR training (-100 for ignored positions)

        Returns:
            PI0Fast_VLAOutput with loss and metrics
        """
        extra_metrics = {}

        # Embed prefix (images + input_ids)
        embs, pad_masks, att_masks = self.embed_prefix(images, image_masks, input_ids, attention_mask)

        # Set causal attention for action tokens based on labels
        if labels is not None:
            labels_len = labels.size(1)
            action_mask = labels != -100  # (batch, labels_len)
            att_masks = att_masks.clone()
            att_masks[:, -labels_len:] = att_masks[:, -labels_len:] | action_mask

        # Create 2D attention mask
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        # Convert to 4D attention mask
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        # Convert embeddings to correct dtype if needed
        if self.paligemma_model.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
            embs = embs.to(dtype=torch.bfloat16)

        # Forward through PaliGemma language model
        def forward_func(embs, att_2d_masks_4d, position_ids):
            outputs = self.paligemma_model.language_model(
                inputs_embeds=embs,
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                use_cache=False,
            )
            return outputs.last_hidden_state

        hidden_states = self._apply_checkpoint(forward_func, embs, att_2d_masks_4d, position_ids)

        # ==================== AR Loss ====================
        ar_loss = None
        if labels is not None:
            labels_len = labels.size(1)
            lang_hidden = hidden_states[:, -labels_len:, :]

            # Shift for next token prediction
            shift_labels = labels[:, 1:]  # (batch, seq_len-1)
            shift_hidden = lang_hidden[:, :-1, :]  # (batch, seq_len-1, hidden_dim)

            # Only compute loss for valid positions (non -100 labels)
            valid_mask = shift_labels != -100  # (batch, seq_len-1)
            valid_hidden = shift_hidden[valid_mask]  # (num_valid, hidden_dim)
            valid_labels = shift_labels[valid_mask]  # (num_valid,)

            def lm_head_func(hidden):
                return self.paligemma_model.lm_head(hidden)

            valid_logits = self._apply_checkpoint(lm_head_func, valid_hidden)  # (num_valid, vocab_size)

            ar_loss = F.cross_entropy(valid_logits, valid_labels)
            extra_metrics["ar_loss"] = ar_loss.detach()

        return PI0Fast_VLAOutput(
            loss=ar_loss,
            logits=None,
            extra_metrics=extra_metrics,
        )

    @torch.no_grad()
    def predict_actions(
        self,
        images: List[torch.Tensor],
        image_masks: List[torch.BoolTensor],
        input_ids: torch.Tensor,
        attention_mask: torch.BoolTensor,
        max_new_tokens: Optional[int] = None,
    ) -> Tensor:
        """Generate action tokens autoregressively.

        Args:
            images: List of image tensors
            image_masks: List of image masks
            input_ids: Token ids (prompt only, without action tokens)
            attention_mask: Attention mask for input_ids
            max_new_tokens: Maximum number of tokens to generate

        Returns:
            Generated action token ids
        """
        if max_new_tokens is None:
            # Default: generate enough tokens for chunk_size actions
            # Each action is encoded as DCT tokens
            max_new_tokens = self.config.chunk_size + 10  # Add buffer for EOS

        # Embed images
        image_embs = []
        for img, _ in zip(images, image_masks, strict=True):
            img_emb = self.paligemma_model.embed_image(img)
            if self.config.remove_image_padding is not None:
                start, end = self.config.remove_image_padding
                img_emb = img_emb[:, start:end]
            image_embs.append(img_emb)
        image_embs = torch.cat(image_embs, dim=1)

        # Embed prompt tokens
        prompt_embs = self.paligemma_model.embed_language_tokens(input_ids)
        prompt_embs = prompt_embs * math.sqrt(prompt_embs.shape[-1])

        # Concatenate image and prompt embeddings
        inputs_embeds = torch.cat([image_embs, prompt_embs], dim=1)

        # Build attention mask
        bsize = input_ids.shape[0]
        num_img_tokens = image_embs.shape[1]
        full_attention_mask = torch.cat(
            [
                torch.ones(bsize, num_img_tokens, dtype=torch.bool, device=input_ids.device),
                attention_mask,
            ],
            dim=1,
        )

        # Convert embeddings to correct dtype
        if self.paligemma_model.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
            inputs_embeds = inputs_embeds.to(dtype=torch.bfloat16)

        # Use PaliGemma's generate method
        # Note: We need to handle the case where inputs_embeds is used instead of input_ids
        generated = self.paligemma_model.paligemma.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=full_attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # Greedy decoding
            pad_token_id=0,
            eos_token_id=1,
        )

        # Extract generated action tokens (remove prompt part)
        # Note: generated includes the full sequence, we need to extract new tokens
        prompt_len = inputs_embeds.shape[1]
        # The generate method returns token ids, not embeddings
        # We need to handle this properly based on PaliGemma's behavior
        action_tokens = generated[:, prompt_len:]

        return action_tokens
