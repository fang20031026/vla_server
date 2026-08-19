from __future__ import annotations

from transformers import PreTrainedModel

from .configuration_lingbotvla import LingbotVlaConfig


_MISSING_IMPL_MESSAGE = (
    "LingbotVLA checkpoints require the original LingbotVlaV2Policy model "
    "implementation. This repository only contains the registration shim for "
    "model_type='lingbotvla'. Vendor the original configuration/model/"
    "processor code into src/models/vla/lingbotvla/ before using this "
    "checkpoint with scripts/infer/infer.sh."
)


class LingbotVlaV2Policy(PreTrainedModel):
    """Placeholder for the external LingbotVLA policy implementation."""

    config_class = LingbotVlaConfig
    base_model_prefix = "lingbotvla"

    def __init__(self, config: LingbotVlaConfig):
        super().__init__(config)
        raise NotImplementedError(_MISSING_IMPL_MESSAGE)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        raise NotImplementedError(_MISSING_IMPL_MESSAGE)
