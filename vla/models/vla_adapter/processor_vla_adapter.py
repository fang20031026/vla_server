from typing import Sequence, Dict
from transformers import ProcessorMixin, BatchFeature


class VlaAdapterProcessor(ProcessorMixin):
    """Processor for VLA Adapter model."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    @classmethod
    def register_auto(cls):
        cls.register_for_auto_class("AutoProcessor")

    def __call__(self, examples: Sequence[Dict]) -> BatchFeature:
        train = "actions" in examples[0]