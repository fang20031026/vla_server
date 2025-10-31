from typing import Sequence, Dict
from transformers import ProcessorMixin


class WallXProcessor(ProcessorMixin):
    """
    A processor for Wall-X model.
    """
    def __init__(
        self,
        **kwargs
    ):
        super().__init__(**kwargs)
        
    def __call__(
        self,
        examples: Sequence[Dict]
    ):
        pass
        
        