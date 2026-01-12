"""Training pipeline entry used by `main.py`.

This module builds the model, processor, dataset, and trainer, then runs training.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch
import wandb
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoConfig, AutoModel, AutoProcessor, HfArgumentParser, PreTrainedModel
from transformers.trainer_callback import ProgressCallback

from src.datasets import VlaDataset
from src.models import ensure_model_registered
from src.utils.formatting import format_big_number

from . import (
    BEMACallback,
    CheckpointCleanupCallback,
    CustomTrainingArguments,
    DataArguments,
    ExtraInfoSaveCallback,
    LoggingProgressCallback,
    ModelArguments,
    RobotTrainer,
    create_processor,
)

module_logger = logging.getLogger(__name__)


def _parse_cfgs(cfgs: dict[str, Any]) -> tuple[ModelArguments, DataArguments, CustomTrainingArguments]:
    """Parse a config dict into structured argument dataclasses."""
    parser = HfArgumentParser((ModelArguments, DataArguments, CustomTrainingArguments))
    model_args, data_args, training_args = parser.parse_dict(cfgs)
    return model_args, data_args, training_args


def _resolve_torch_dtype(model_args: ModelArguments) -> torch.dtype | None:
    """Resolve torch dtype used when creating/loading the model.

    Priority:
    1. flash_attention_2 requires bfloat16 (technical requirement)
    2. Explicit model_args.torch_dtype if specified
    3. None (use model default)
    """
    # Priority 1: flash_attention_2 requires bfloat16
    if model_args.attn_implementation == "flash_attention_2":
        return torch.bfloat16

    # Priority 2: Explicit torch_dtype from config
    if model_args.torch_dtype is not None:
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        if model_args.torch_dtype not in dtype_map:
            raise ValueError(f"Invalid torch_dtype: {model_args.torch_dtype}. Must be one of {list(dtype_map.keys())}")
        return dtype_map[model_args.torch_dtype]

    return None


def _build_model(
    model_args: ModelArguments,
    training_args: CustomTrainingArguments,
    *,
    is_main: bool,
) -> PreTrainedModel:
    """Build the model from a local path or from a registered config."""
    ensure_model_registered(model_args.model_name_or_path)

    torch_dtype = _resolve_torch_dtype(model_args)
    model_path = Path(model_args.model_name_or_path)
    if model_path.exists():
        config = AutoConfig.from_pretrained(
            model_args.model_name_or_path,
            **model_args.to_config_kwargs(),
        )
        model = AutoModel.from_pretrained(
            model_args.model_name_or_path,
            config=config,
            attn_implementation=model_args.attn_implementation,
            torch_dtype=torch_dtype,
        )
        if is_main:
            module_logger.info("Loaded model from %s", model_args.model_name_or_path)
        return model

    config = AutoConfig.for_model(
        model_type=model_args.model_name_or_path,
        **model_args.to_config_kwargs(),
    )
    model = AutoModel.from_config(
        config,
        attn_implementation=model_args.attn_implementation,
        torch_dtype=torch_dtype,
    )
    if is_main:
        module_logger.info("Created model from config and training from scratch")
    return model


def _normalize_bema_kwargs(bema_kwargs: dict[str, Any] | str | None) -> dict[str, Any]:
    """Normalize BEMA kwargs into a dict."""
    if bema_kwargs is None:
        return {}
    if isinstance(bema_kwargs, dict):
        return bema_kwargs
    if isinstance(bema_kwargs, str):
        parsed = json.loads(bema_kwargs)
        if not isinstance(parsed, dict):
            raise TypeError(f"bema_kwargs JSON must decode to a dict, got {type(parsed)}")
        return parsed
    raise TypeError(f"bema_kwargs must be a dict, str, or None, got {type(bema_kwargs)}")


def _maybe_apply_lora(
    model: PreTrainedModel,
    model_args: ModelArguments,
    training_args: CustomTrainingArguments,
    *,
    is_main: bool,
) -> PreTrainedModel:
    """Apply LoRA to a model and optionally save the base model for portability."""
    if not model_args.use_lora:
        return model

    if model_args.lora_target_modules is None:
        raise ValueError(
            "lora_target_modules must be specified when use_lora=True. "
            "Examples: ['q_proj', 'v_proj'] for attention only, or "
            "['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'] for full coverage",
        )

    if is_main:
        module_logger.info("Applying LoRA configuration...")

    is_resuming = bool(getattr(training_args, "resume_from_checkpoint", None))
    base_model_dir = Path(training_args.output_dir) / "base_model"
    if is_main and not is_resuming:
        if base_model_dir.exists():
            module_logger.info("Base model already exists at %s; skipping save", base_model_dir)
        else:
            base_model_dir.mkdir(parents=True, exist_ok=True)
            module_logger.info("Saving base model to %s for checkpoint portability...", base_model_dir)
            model.save_pretrained(
                base_model_dir,
                safe_serialization=True,
            )
    elif is_main and is_resuming and not base_model_dir.exists():
        module_logger.warning(
            "Resuming LoRA training but base model dir not found at %s; checkpoints may be less portable",
            base_model_dir,
        )

    if model_args.lora_task_type is not None:
        try:
            task_type = TaskType[model_args.lora_task_type]
        except KeyError:
            raise ValueError(
                f"Invalid lora_task_type: {model_args.lora_task_type}. "
                f"Must be one of: {', '.join([t.name for t in TaskType])}",
            )
    else:
        task_type = None
        if is_main:
            module_logger.info("lora_task_type not specified, PEFT will infer from model config")

    lora_config = LoraConfig(
        task_type=task_type,
        r=model_args.lora_r,
        lora_alpha=model_args.lora_alpha,
        lora_dropout=model_args.lora_dropout,
        target_modules=model_args.lora_target_modules,
        modules_to_save=model_args.lora_modules_to_save,
    )

    model = get_peft_model(model, lora_config)

    if is_main:
        module_logger.info("LoRA configuration applied successfully")
        module_logger.info("  - Target modules: %s", model_args.lora_target_modules)
        module_logger.info("  - LoRA rank (r): %s", model_args.lora_r)
        module_logger.info("  - LoRA alpha: %s", model_args.lora_alpha)
        module_logger.info("  - LoRA dropout: %s", model_args.lora_dropout)
        if model_args.lora_modules_to_save:
            module_logger.info("  - Modules to save (full params): %s", model_args.lora_modules_to_save)
        model.print_trainable_parameters()

    return model


def _build_processor(model_args: ModelArguments, model: PreTrainedModel, *, is_main: bool) -> Any:
    """Create a processor from pretrained files or fall back to a local factory."""
    processor_name_or_path = model_args.processor_name_or_path or model_args.model_name_or_path
    if is_main:
        module_logger.info("Creating processor from %s", processor_name_or_path)

    # try:
    #     return AutoProcessor.from_pretrained(
    #         processor_name_or_path,
    #         **model_args.processor_kwargs,
    #     )
    # except (OSError, ValueError) as e:
    #     if is_main:
    #         module_logger.warning(
    #             "AutoProcessor.from_pretrained failed for %s (%s); falling back to built-in processor",
    #             processor_name_or_path,
    #             e,
    #         )
    return create_processor(model.config.model_type, **model_args.processor_kwargs)


def _extract_camera_keys_filter(processor: Any, *, is_main: bool) -> list[str] | None:
    """Extract a camera key whitelist from a processor key_mapping, if available."""
    key_mapping = getattr(processor, "key_mapping", None)
    if not isinstance(key_mapping, dict):
        return None
    images_mapping = key_mapping.get("images")
    if not isinstance(images_mapping, dict):
        return None
    camera_keys_filter = list(images_mapping.values())
    if is_main:
        module_logger.info("Filtering camera keys to load: %s", camera_keys_filter)
    return camera_keys_filter


def _build_dataset(
    data_args: DataArguments,
    training_args: CustomTrainingArguments,
    processor: Any,
    *,
    camera_keys_filter: list[str] | None,
) -> VlaDataset:
    """Create the training and evaluation datasets."""
    return VlaDataset(
        robot_datasets=data_args.robot_datasets,
        seed=training_args.seed,
        per_sample_transform=getattr(processor, "input_transforms", None),
        per_sample_transform_eval=getattr(processor, "eval_transforms", None),
        camera_keys_filter=camera_keys_filter,
        video_resolution=data_args.video_resolution,
    )


def _build_trainer(
    *,
    model: PreTrainedModel,
    processor: Any,
    dataset: VlaDataset,
    data_args: DataArguments,
    training_args: CustomTrainingArguments,
) -> RobotTrainer:
    """Create a Trainer instance and register repository callbacks."""
    trainer = RobotTrainer(
        model=model,
        train_dataset=dataset,
        eval_dataset=dataset.eval_datasets,
        args=training_args,
        data_collator=processor,
        processing_class=processor,
    )

    trainer.remove_callback(ProgressCallback)
    trainer.add_callback(LoggingProgressCallback())
    trainer.add_callback(ExtraInfoSaveCallback(data_args=data_args))

    if training_args.bema_enabled:
        module_logger.info("Using BEMA to update the model weights")
        bema_kwargs = _normalize_bema_kwargs(training_args.bema_kwargs)
        trainer.add_callback(BEMACallback(**bema_kwargs))

    if training_args.checkpoint_cleanup_on_train_end:
        trainer.add_callback(CheckpointCleanupCallback())

    return trainer


def _finalize_training(trainer: RobotTrainer, *, is_main: bool) -> None:
    """Finalize external integrations and release trainer resources."""
    if is_main:
        try:
            wandb.finish()
        except Exception as e:
            module_logger.debug("wandb.finish failed: %s", e)

    try:
        if hasattr(trainer, "model_wrapped") and hasattr(trainer.model_wrapped, "destroy"):
            trainer.model_wrapped.destroy()
    except Exception as e:
        if is_main:
            module_logger.debug("Trainer engine destroy failed: %s", e)


def train(cfgs: dict[str, Any], is_main: bool) -> None:
    """Train a VLA model with optional LoRA fine-tuning.

    This function handles the complete training pipeline including:
    - Model initialization (from pretrained or from scratch)
    - Optional LoRA adapter application for parameter-efficient fine-tuning
    - Processor and dataset creation
    - Training execution with custom callbacks
    - Cleanup and resource management

    Args:
        cfgs: Configuration dictionary containing model, data, and training arguments.
              Should be compatible with HfArgumentParser for ModelArguments,
              DataArguments, and CustomTrainingArguments.
        is_main: Whether this is the main process in distributed training.
                 Used to control logging and file I/O operations.
    """
    model_args, data_args, training_args = _parse_cfgs(cfgs)

    model = _build_model(
        model_args,
        training_args,
        is_main=is_main,
    )
    model = _maybe_apply_lora(
        model,
        model_args,
        training_args,
        is_main=is_main,
    )

    processor = _build_processor(model_args, model, is_main=is_main)
    camera_keys_filter = _extract_camera_keys_filter(processor, is_main=is_main)

    dataset = _build_dataset(
        data_args,
        training_args,
        processor,
        camera_keys_filter=camera_keys_filter,
    )

    if is_main:
        module_logger.info("Output dir: %s", training_args.output_dir)
        module_logger.info(
            "dataset.num_frames=%s (%s)",
            dataset.num_frames,
            format_big_number(dataset.num_frames),
        )
        module_logger.info(
            "dataset.num_episodes=%s (%s)",
            dataset.num_episodes,
            format_big_number(dataset.num_episodes),
        )

    trainer = _build_trainer(
        model=model,
        processor=processor,
        dataset=dataset,
        data_args=data_args,
        training_args=training_args,
    )

    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)

    if is_main:
        module_logger.info("Training completed")

    _finalize_training(trainer, is_main=is_main)
