"""Dataclass-based configuration for training, data, and model arguments."""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Union

from transformers import TrainingArguments

# LoRA default configuration constants
LORA_DEFAULT_RANK = 8
LORA_DEFAULT_ALPHA = 16
LORA_DEFAULT_DROPOUT = 0.05

@dataclass
class ModelArguments:
    """Arguments for model configuration and initialization.

    Includes model path, attention implementation, processor settings,
    and LoRA fine-tuning configuration.
    """
    # Meta parameter keys that should not be passed to model config
    _META_KEYS = frozenset({
        "model_name_or_path",
        "attn_implementation",
        "torch_dtype",
        "model_kwargs",
        "processor_name_or_path",
        "processor_kwargs",
        "use_lora",
        "lora_r",
        "lora_alpha",
        "lora_dropout",
        "lora_target_modules",
        "lora_modules_to_save",
        "lora_task_type",
    })

    model_name_or_path: str = field(
        default="pi0",
        metadata={"help": "Model name (e.g., 'pi0', 'pi05', 'rdt2fm') or path to local model checkpoint"}
    )
    attn_implementation: str = field(
        default="flash_attention_2",
        metadata={"help": "Attention implementation: 'eager' or 'flash_attention_2'"}
    )
    torch_dtype: Optional[str] = field(
        default=None,
        metadata={"help": "Torch dtype for model weights: 'bfloat16', 'float16', 'float32', or None (auto-detect)"}
    )
    model_kwargs: Dict[str, Any] = field(
        default_factory=dict,
        metadata={"help": "Additional keyword arguments passed to the model during initialization"}
    )
    processor_name_or_path: Optional[str] = field(
        default=None,
        metadata={"help": "Processor name or path. If None, uses model_name_or_path"}
    )
    processor_kwargs: Dict[str, Any] = field(
        default_factory=dict,
        metadata={"help": "Additional keyword arguments passed to the processor during initialization"}
    )

    # ===== LoRA Configuration =====
    use_lora: bool = field(
        default=False,
        metadata={"help": "Whether to use LoRA for parameter-efficient fine-tuning"}
    )
    lora_r: int = field(
        default=LORA_DEFAULT_RANK,
        metadata={"help": "LoRA rank (r). Higher rank = more capacity but more parameters. Typical values: 8, 16, 32, 64"}
    )
    lora_alpha: int = field(
        default=LORA_DEFAULT_ALPHA,
        metadata={"help": "LoRA scaling parameter (alpha). Usually set to 2*lora_r"}
    )
    lora_dropout: float = field(
        default=LORA_DEFAULT_DROPOUT,
        metadata={"help": "Dropout probability for LoRA layers"}
    )
    lora_target_modules: Optional[List[str]] = field(
        default=None,
        metadata={
            "help": "List of module names to apply LoRA. If None, uses model-specific defaults. "
                    "Examples: ['q_proj', 'v_proj'] for attention only, "
                    "['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'] for full coverage"
        }
    )
    lora_modules_to_save: Optional[List[str]] = field(
        default=None,
        metadata={
            "help": "Additional modules to train with full parameters (not LoRA). "
                    "Useful for task-specific heads. Example: ['value_head', 'action_expert']"
        }
    )
    lora_task_type: Optional[str] = field(
        default=None,
        metadata={"help": "PEFT task type: CAUSAL_LM, SEQ_CLS, SEQ_2_SEQ_LM, etc. If None, PEFT will infer from model config"}
    )

    def to_config_kwargs(self, drop_none: bool = True) -> Dict[str, Any]:
        """Convert arguments to model configuration dictionary.

        Args:
            drop_none: Whether to remove keys with None values. Default True.

        Returns:
            Dictionary of configuration parameters for model initialization.
            Excludes meta parameters (model_name_or_path, processor settings, LoRA configs).
        """
        d = asdict(self)
        # Remove meta parameters from config
        for k in list(d.keys()):
            if k in self._META_KEYS:
                d.pop(k)
        d.update(**self.model_kwargs)
        if drop_none:
            d = {k: v for k, v in d.items() if v is not None}
        return d

@dataclass
class DataArguments:
    """Arguments for dataset configuration.

    Specifies robot datasets to load and video resolution settings.
    """
    robot_datasets: List[Dict[str, Any]] = field(
        default_factory=list,
        metadata={"help": "List of robot dataset configurations to load and merge for training"}
    )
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
    """Extended TrainingArguments with BEMA callback support.

    Adds BEMA (Better EMA) configuration on top of HuggingFace's
    standard training arguments.
    """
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
    bema_kwargs: Optional[Union[Dict[str, Any], str]] = field(
        default=None,
        metadata={
            "help": "BEMACallback key word arguments."
        },
    )

    checkpoint_cleanup_on_train_end: bool = field(
        default=True,
        metadata={
            "help": (
                "If True, prune each `checkpoint-*` directory under `output_dir` after training finishes, "
                "keeping only inference-related artifacts (e.g., model weights/config, processor, extra_args). "
                "This will make checkpoints unusable for resume."
            )
        },
    )
    checkpoint_cleanup_keep_patterns: Optional[List[str]] = field(
        default=None,
        metadata={
            "help": (
                "Optional list of glob patterns (matched against top-level entries inside each checkpoint dir) to keep "
                "when `checkpoint_cleanup_on_train_end=True`. If None, a reasonable default keep-list is used."
            )
        },
    )
