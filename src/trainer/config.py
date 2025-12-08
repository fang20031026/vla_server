
from dataclasses import asdict, dataclass, field
from typing import Dict, Any, List, Optional, Union
import pathlib
from transformers import TrainingArguments

@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="pi0")
    attn_implementation: str = field(default="flash_attention_2")
    model_kwargs: dict = field(default_factory=dict)
    processor_name_or_path: str = field(default=None)
    processor_kwargs: dict = field(default_factory=dict)
    
    def to_config_kwargs(self, drop_none: bool = True) -> Dict[str, Any]:
        d = asdict(self)
        meta_keys = {
            "model_name_or_path",
            "attn_implementation",
            "model_kwargs",
            "processor_name_or_path",
            "processor_kwargs",
        }
        for k in list(d.keys()):
            if k in meta_keys:
                d.pop(k)
        d.update(**self.model_kwargs)
        if drop_none:
            d = {k: v for k, v in d.items() if v is not None}
        return d

@dataclass
class DataArguments:
    robot_datasets: List[Dict[str, Any]] = field(default_factory=list)
    video_resolution: Optional[List[int]] = field(
        default=None,
        metadata={
            "help": "Video resolution [height, width] for loading videos. "
                    "If specified, will use videos_{height}_{width}_path from info.json. "
                    "Example: [224, 224] will use video_224_224_path"
        }
    )


@dataclass
class CustomTrainingArguments(TrainingArguments):
    if hasattr(TrainingArguments, "_VALID_DICT_FIELDS"):
        _VALID_DICT_FIELDS = TrainingArguments._VALID_DICT_FIELDS + [
            "bema_kwargs",
        ]
    else:
        _VALID_DICT_FIELDS = [
            "accelerator_config",
            "fsdp_config",
            "deepspeed",
            "gradient_checkpointing_kwargs",
            "lr_scheduler_kwargs",
            "bema_kwargs",
        ]

    bema_enabled: bool = field(
        default=False,
        metadata={
            "help": "If True, use BEMACallback to update the model weights."
        },
    )
    bema_kwargs: Optional[Union[dict[str, Any], str]] = field(
        default=None,
        metadata={
            "help": "BEMACallback key word arguments."
        },
    )
