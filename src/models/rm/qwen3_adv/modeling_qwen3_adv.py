import logging
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
from transformers import PreTrainedModel, Qwen3VLForConditionalGeneration
from transformers.modeling_outputs import ModelOutput

from .configuration_qwen3_adv import Qwen3AdvConfig

logger = logging.getLogger(__name__)


@dataclass
class Qwen3AdvOutput(ModelOutput):
    """
    Output class for Qwen3 Advantage model.

    Args:
        loss: The main training loss.
        extra_metrics: Dictionary containing additional loss terms and metrics for logging.
    """

    loss: Optional[torch.FloatTensor] = None
    extra_metrics: Optional[Dict[str, torch.FloatTensor]] = None


class Qwen3AdvModel(PreTrainedModel):
    """Qwen3 Advantage Model for predicting value difference between two states."""

    config_class = Qwen3AdvConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True

    _supports_flash_attn_2 = True
    _supports_sdpa = True

    def __init__(self, config: Qwen3AdvConfig):
        super().__init__(config)
        self.config = config
        self.model = Qwen3VLForConditionalGeneration(config=config.vl_config)

        # Regression head for advantage prediction
        # Input: hidden_size (2048 for Qwen3-VL-2B), Output: 1 (scalar advantage)
        self.hidden_size = config.vl_config.text_config.hidden_size
        self.adv_head = nn.Linear(self.hidden_size, 1)

        self.loss_fct = nn.MSELoss()

        self.gradient_checkpointing = False
        self.post_init()

        # Configure parameter gradient settings
        self.set_param_grad()

    def set_param_grad(self):
        """Configure which parameters require gradients based on model config."""
        # Freeze vision tower if specified
        if self.config.freeze_vision_tower:
            if hasattr(self.model, "visual"):
                vision_tower = self.model.visual
                for param in vision_tower.parameters():
                    param.requires_grad = False
                num_params = sum(p.numel() for p in vision_tower.parameters())
                logger.info(f"Vision tower frozen: {num_params:,} parameters")
            else:
                logger.warning("visual not found in model structure")

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        pixel_values: torch.FloatTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        labels: Optional[torch.FloatTensor] = None,
    ):
        """
        Forward pass for advantage prediction.

        Args:
            input_ids: Input token IDs (batch, seq_len)
            pixel_values: Input images (includes both state1 and state2 images)
            attention_mask: Attention mask (batch, seq_len)
            image_grid_thw: Image grid dimensions (T, H, W) for each image
            labels: Advantage values for training (batch,), float tensor
        """
        # Get hidden states from the model
        outputs = self.model.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            image_grid_thw=image_grid_thw,
            use_cache=False,
            output_hidden_states=True,
        )
        # import ipdb;ipdb.set_trace()
        # Extract hidden states at last position: (batch, hidden_size)
        hidden_states = outputs.last_hidden_state[:, -1, :]

        # Apply regression head: (batch, 1) -> (batch,)
        advantage = self.adv_head(hidden_states).squeeze(-1)
        print(advantage)

        loss = None
        extra_metrics = {}

        if labels is not None:
            # labels shape: (batch,) containing float advantage values
            with torch.autocast("cuda", enabled=False):
                loss = self.loss_fct(advantage.float(), labels.float())

            # Compute MAE as additional metric
            mae = torch.abs(advantage - labels).mean()
            extra_metrics["adv_mae"] = mae

        return Qwen3AdvOutput(
            loss=loss,
            extra_metrics=extra_metrics if extra_metrics else None,
        )

    @torch.no_grad()
    def predict_advantage(
        self,
        input_ids: torch.LongTensor,
        pixel_values: torch.FloatTensor,
        attention_mask: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
    ):
        """
        Predict advantage for inference.

        Args:
            input_ids: Input token IDs (batch, seq_len)
            pixel_values: Input images (includes both state1 and state2 images)
            attention_mask: Attention mask (batch, seq_len)
            image_grid_thw: Image grid dimensions (T, H, W) for each image

        Returns:
            torch.Tensor: Predicted advantage values, shape (batch,)
        """
        outputs = self.model.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            image_grid_thw=image_grid_thw,
            use_cache=False,
        )

        hidden_states = outputs.last_hidden_state[:, -1, :]
        advantage = self.adv_head(hidden_states).squeeze(-1)  # (batch,)

        return advantage
