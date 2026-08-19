from __future__ import annotations

from transformers import PretrainedConfig


class LingbotVlaConfig(PretrainedConfig):
    """Configuration shim for LingbotVLA checkpoints."""

    model_type = "lingbotvla"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
