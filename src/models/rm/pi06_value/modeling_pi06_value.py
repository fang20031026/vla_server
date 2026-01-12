
import torch
import torch.nn as nn
import logging
from dataclasses import dataclass
from typing import Optional, Dict

from transformers import (
    PreTrainedModel,
    Gemma3ForConditionalGeneration,
)
from transformers.modeling_outputs import ModelOutput

from .configuration_pi06_value import Pi06ValueConfig

logger = logging.getLogger(__name__)

@dataclass
class PI06_ValueOutput(ModelOutput):
    """
    Output class for PI06 Value Function model.

    Args:
        loss (`torch.FloatTensor` of shape `(1,)`, *optional*):
            The main training loss.
        extra_metrics (`Dict[str, torch.FloatTensor]`, *optional*):
            Dictionary containing additional loss terms and metrics for logging.
    """
    loss: Optional[torch.FloatTensor] = None
    extra_metrics: Optional[Dict[str, torch.FloatTensor]] = None


class Pi06ValueModel(PreTrainedModel):

    config_class = Pi06ValueConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True

    _supports_flash_attn_2 = True
    _supports_sdpa = True

    _can_compile_fullgraph = True
    _supports_flex_attn = True
    _supports_attention_backend = True

    def __init__(
        self,
        config: Pi06ValueConfig
    ):
        super().__init__(config)
        self.config = config
        self.model = Gemma3ForConditionalGeneration(config=config.vl_config)

        # Custom classification head for value prediction
        # Input: hidden_size (640), Output: 202 value bins (0-201)
        self.hidden_size = config.vl_config.text_config.hidden_size
        self.num_value_bins = config.num_value_bins
        
        self.register_buffer(
            "bin_values",
            torch.linspace(-1.0, 0.0, self.num_value_bins, dtype=torch.float32),
            persistent=False,
        )
        self.value_head = nn.Linear(self.hidden_size, self.num_value_bins, bias=False)
        # self.value_head = nn.Linear(self.hidden_size, self.num_value_bins)
        
        self.loss_fct = nn.CrossEntropyLoss()

        self.gradient_checkpointing = False
        self.post_init()

        # Configure parameter gradient settings
        self.set_param_grad()

    def set_param_grad(self):
        """Configure which parameters require gradients based on model config."""
        # Freeze vision tower if specified
        if self.config.freeze_vision_tower:
            if hasattr(self.model.model, 'vision_tower'):
                vision_tower = self.model.model.vision_tower
                for param in vision_tower.parameters():
                    param.requires_grad = False
                num_params = sum(p.numel() for p in vision_tower.parameters())
                logger.info(f"Vision tower frozen: {num_params:,} parameters")
            else:
                logger.warning("vision_tower not found in model structure")

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        pixel_values: torch.FloatTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
    ):
        # Get hidden states from the model
        outputs = self.model.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            use_cache=False,
            output_hidden_states=True,
        )

        # Extract hidden states at last position: (batch, hidden_size)
        hidden_states = outputs.last_hidden_state[:, -1, :]

        # Apply custom classification head: (batch, 202)
        value_logits = self.value_head(hidden_states)

        loss = None
        extra_metrics = {}

        if labels is not None:
            # labels shape: (batch,) containing bin indices 0-201
            with torch.autocast("cuda", enabled=False):
                loss = self.loss_fct(value_logits.float(), labels)

            # Compute accuracy
            predictions = torch.argmax(value_logits, dim=-1)  # (batch,)
            correct = (predictions == labels)
            accuracy = correct.float().mean()
            extra_metrics['value_accuracy'] = accuracy
        return PI06_ValueOutput(
            loss=loss,
            extra_metrics=extra_metrics if extra_metrics else None,
        )

    @torch.no_grad()
    def predict_value(
        self,
        input_ids: torch.LongTensor,
        pixel_values: torch.FloatTensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_normalized: bool = True,
        use_expectation: bool = True,
    ):
        """
        Predict value for inference.

        Args:
            input_ids: Input token IDs (batch, seq_len)
            pixel_values: Input images (batch, num_images, channels, height, width)
            attention_mask: Attention mask (batch, seq_len)
            return_normalized: If True, return normalized values in [-1, 0].
                             If False, return bin indices in [0, num_value_bins-1]
            use_expectation: If True, use soft selection (expectation over distribution).
                           If False, use hard selection (argmax). Only applies when return_normalized=True.
                           Default: True (recommended for better accuracy)

        Returns:
            torch.Tensor: Predicted values
                - If return_normalized=True: shape (batch,), values in [-1, 0]
                - If return_normalized=False: shape (batch,), bin indices in [0, num_value_bins-1]
        """
        outputs = self.model.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            use_cache=False,
        )

        hidden_states = outputs.last_hidden_state[:, -1, :]
        value_logits = self.value_head(hidden_states)  # (batch, num_value_bins)

        if return_normalized:
            if use_expectation:
                # Soft selection: compute expectation over the distribution
                probs = torch.softmax(value_logits, dim=-1, dtype=torch.float32)  # (batch, num_value_bins)
                bin_values = self.bin_values.to(value_logits.device)
                normalized_values = (probs * bin_values).sum(dim=-1)  # (batch,)
                return normalized_values
            else:
                # Hard selection: argmax (original behavior)
                predicted_bins = torch.argmax(value_logits, dim=-1)  # (batch,)
                # Convert bin indices to normalized values
                normalized_values = -1.0 + predicted_bins.float() / (self.num_value_bins - 1)
                return normalized_values
        else:
            # Return bin indices
            predicted_bins = torch.argmax(value_logits, dim=-1)
            return predicted_bins
