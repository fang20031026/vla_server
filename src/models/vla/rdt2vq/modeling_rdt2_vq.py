import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import (
    Qwen2_5_VLForConditionalGeneration, PreTrainedModel, GenerationConfig
)
from transformers.modeling_outputs import ModelOutput
from dataclasses import dataclass

from typing import Optional, Union, Tuple, Dict
from .configuration_rdt2_vq import RDT2VQConfig


@dataclass
class RDT2VQOutput(ModelOutput):
    """
    Output class for RDT2VQ model.

    Args:
        loss (`torch.FloatTensor` of shape `(1,)`, *optional*):
            The main training loss (AR cross entropy).
        extra_metrics (`Dict[str, torch.FloatTensor]`, *optional*):
            Dictionary containing additional loss terms and metrics for logging.
    """
    loss: Optional[torch.FloatTensor] = None
    extra_metrics: Optional[Dict[str, torch.FloatTensor]] = None


class RDT2VQModel(PreTrainedModel):
    """
    RDT2-VQ: Vision-Language-Action model with VQ-VAE action tokenization.

    This model uses Qwen2.5-VL as the backbone and performs pure autoregressive
    training on pre-computed action tokens. Action tokens are computed offline
    and stored in the dataset, so the model does not need VQ-VAE encoding at
    training time.

    For inference, action tokens are decoded using the VQ-VAE decoder in the
    processor's post_process method.
    """
    config_class = RDT2VQConfig
    supports_gradient_checkpointing = True
    _supports_flash_attn_2 = True

    def __init__(
        self,
        config: RDT2VQConfig,
    ):
        super().__init__(config)
        self.config = config

        # Load VLM backbone
        self.vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "robotics-diffusion-transformer/RDT2-VQ",
            attn_implementation="flash_attention_2",
            torch_dtype=torch.bfloat16,
        )

        # Configure generation settings
        self.vlm.generation_config = GenerationConfig(
            attn_implementation="flash_attention_2",
            bos_token_id=151643,
            do_sample=True,
            eos_token_id=[151645, 151643],
            pad_token_id=151643,
            repetition_penalty=1.05,
            temperature=1e-6,
            use_cache=True,
        )

        self.gradient_checkpointing = False
        self.post_init()

    def _set_gradient_checkpointing(self, enable: bool = True, gradient_checkpointing_func=None):
        """Enable or disable gradient checkpointing for the VLM."""
        self.gradient_checkpointing = enable
        if hasattr(self.vlm, "gradient_checkpointing_enable"):
            if enable:
                self.vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            elif hasattr(self.vlm, "gradient_checkpointing_disable"):
                self.vlm.gradient_checkpointing_disable()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Union[Tuple, RDT2VQOutput]:
        """
        Forward pass for pure AR training.

        Args:
            input_ids: Token IDs (prompt + pre-computed action tokens)
            attention_mask: Attention mask
            pixel_values: Preprocessed image pixels
            image_grid_thw: Image grid dimensions for Qwen2.5-VL
            labels: Token labels for AR loss computation (-100 for ignored positions)
            **kwargs: Additional arguments passed to VLM

        Returns:
            RDT2VQOutput containing loss and optional extra metrics
        """
        # Forward through VLM with labels for AR loss
        output = self.vlm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            labels=labels,
        )

        extra_metrics = {}
        if output.loss is not None:
            extra_metrics["ar_loss"] = output.loss.detach()

        return RDT2VQOutput(
            loss=output.loss,
            extra_metrics=extra_metrics,
        )

    @torch.no_grad()
    def predict_actions(self, inputs: dict[str, Tensor], max_new_tokens: int = 30, **kwargs) -> Tensor:
        """
        Generate action tokens autoregressively.

        Args:
            inputs: Dictionary containing input_ids, attention_mask, pixel_values, etc.
            max_new_tokens: Maximum number of tokens to generate

        Returns:
            Generated action token IDs (need to be decoded by processor)
        """
        self.eval()

        # Generate action tokens
        batch_generated_ids = self.vlm.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
        )

        # Extract generated tokens (excluding input tokens)
        input_len = inputs["input_ids"].shape[1]
        action_token_ids = batch_generated_ids[:, input_len:]

        return action_token_ids
