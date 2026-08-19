"""LingbotVLA model registration.

This module registers the checkpoint's ``model_type=lingbotvla`` so loading
fails with an actionable error until the original model implementation is
vendored into this package.
"""

from transformers import AutoConfig, AutoModel, AutoProcessor

from .configuration_lingbotvla import LingbotVlaConfig
from .modeling_lingbotvla import LingbotVlaV2Policy
from .processor_lingbotvla import LingbotVlaProcessor

__all__ = [
    "LingbotVlaConfig",
    "LingbotVlaProcessor",
    "LingbotVlaV2Policy",
]

AutoConfig.register("lingbotvla", LingbotVlaConfig)
AutoModel.register(LingbotVlaConfig, LingbotVlaV2Policy)
AutoProcessor.register(LingbotVlaConfig, LingbotVlaProcessor)
