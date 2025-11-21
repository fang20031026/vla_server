
import torch
from typing import Optional, Dict

from transformers import (
    PreTrainedModel,
    Gemma3ForConditionalGeneration,
)
from transformers.modeling_outputs import ModelOutput

from .configuration_pi06_value import Pi06ValueConfig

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
        # self.model.to(torch.bfloat16)
        self.gradient_checkpointing = False
        # self.model.model
        self.post_init()

    def _set_gradient_checkpointing(self, enable: bool = True, gradient_checkpointing_func=None):
        """Enable gradient checkpointing for the inner model."""
        if hasattr(self.model, "_set_gradient_checkpointing"):
            self.model._set_gradient_checkpointing(enable, gradient_checkpointing_func)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        pixel_values: torch.FloatTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
    ):
        return self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            labels=labels,
            use_cache=False,
        )