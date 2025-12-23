import os
import torch
import wandb
import logging
from typing import Dict, Any

from transformers import (
    HfArgumentParser,
    AutoConfig,
    AutoModel,
    AutoProcessor
)
from transformers.utils import logging as hf_logging
from transformers.trainer_callback import ProgressCallback
from peft import LoraConfig, get_peft_model, TaskType

from . import (
    DataArguments,
    ModelArguments,
    CustomTrainingArguments,
    ExtraInfoSaveCallback,
    LoggingProgressCallback,
    BEMACallback,
    create_processor,
    RobotTrainer,
)

from src.models import ensure_model_registered
from src.datasets import VlaDataset
from src.utils.utils import format_big_number, WarningFilter

from datasets import disable_caching
disable_caching()

logging.getLogger().addFilter(WarningFilter())

def train(cfgs: Dict[str, Any], is_main: bool) -> None:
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

    Raises:
        ValueError: If LoRA is enabled but lora_target_modules is not specified,
                    or if lora_task_type is invalid.
        OSError: If model files cannot be loaded or saved.

    Example:
        >>> cfgs = {
        ...     "model_name_or_path": "pi0",
        ...     "robot_datasets": [...],
        ...     "output_dir": "/path/to/output",
        ...     "max_steps": 10000,
        ... }
        >>> train(cfgs, is_main=True)
    """
    # Prepare args for model, data and training
    parser = HfArgumentParser((ModelArguments, DataArguments, CustomTrainingArguments))
    model_args, data_args, training_args = parser.parse_dict(cfgs)

    # Configure logging early
    if is_main:
        hf_logging.set_verbosity_info()
        hf_logging.disable_default_handler()
        hf_logging.enable_propagation()

    # Register model type
    ensure_model_registered(model_args.model_name_or_path)

    # === Create model === #
    # Choose dtype when flash attention requested
    use_flash2 = (model_args.attn_implementation == "flash_attention_2")
    dtype = torch.bfloat16 if use_flash2 else None
    if os.path.exists(model_args.model_name_or_path):
        # Load config from pretrained path
        config = AutoConfig.from_pretrained(
            model_args.model_name_or_path,
            **model_args.to_config_kwargs(),
        )
        # Load model from pretrained path
        model = AutoModel.from_pretrained(
            model_args.model_name_or_path,
            config=config,
            attn_implementation=model_args.attn_implementation,
            torch_dtype=dtype
        )
        if is_main:
            logging.info(f"Loaded model from {model_args.model_name_or_path}")
    else:
        # Create model from config
        config = AutoConfig.for_model(
            model_type=model_args.model_name_or_path,
            **model_args.to_config_kwargs()
        )
        model = AutoModel.from_config(
            config,
            attn_implementation=model_args.attn_implementation,
            torch_dtype=dtype
        )
        if is_main:
            logging.info(f"Created model from config and train from scratch")
    
    # === Apply LoRA if requested === #
    if model_args.use_lora:
        # Validate configuration early
        if model_args.lora_target_modules is None:
            raise ValueError(
                "lora_target_modules must be specified when use_lora=True. "
                "Examples: ['q_proj', 'v_proj'] for attention only, or "
                "['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'] for full coverage"
            )

        if is_main:
            logging.info("Applying LoRA configuration...")

        # Save base model for checkpoint portability (only on main process)
        base_model_save_path = os.path.join(training_args.output_dir, "base_model")
        if is_main:
            os.makedirs(base_model_save_path, exist_ok=True)
            logging.info(f"Saving base model to {base_model_save_path} for checkpoint portability...")
            model.save_pretrained(
                base_model_save_path,
                safe_serialization=True,
            )

        if model_args.lora_task_type is not None:
            try:
                task_type = TaskType[model_args.lora_task_type]
            except KeyError:
                raise ValueError(
                    f"Invalid lora_task_type: {model_args.lora_task_type}. "
                    f"Must be one of: {', '.join([t.name for t in TaskType])}"
                )
        else:
            # Let PEFT infer task type from model config
            task_type = None
            if is_main:
                logging.info(f"lora_task_type not specified, PEFT will infer from model config")

        # Create LoRA configuration
        lora_config = LoraConfig(
            task_type=task_type,
            r=model_args.lora_r,
            lora_alpha=model_args.lora_alpha,
            lora_dropout=model_args.lora_dropout,
            target_modules=model_args.lora_target_modules,
            modules_to_save=model_args.lora_modules_to_save,
        )

        # Apply LoRA to model
        model = get_peft_model(model, lora_config)

        if is_main:
            logging.info("LoRA configuration applied successfully")
            logging.info(f"  - Target modules: {model_args.lora_target_modules}")
            logging.info(f"  - LoRA rank (r): {model_args.lora_r}")
            logging.info(f"  - LoRA alpha: {model_args.lora_alpha}")
            logging.info(f"  - LoRA dropout: {model_args.lora_dropout}")
            if model_args.lora_modules_to_save:
                logging.info(f"  - Modules to save (full params): {model_args.lora_modules_to_save}")

            # Print trainable parameters info
            model.print_trainable_parameters()

    # === Create processor === #
    if is_main:
        logging.info(f"Creating processor")
    try:
        processor = AutoProcessor.from_pretrained(
            model_args.model_name_or_path,
            **model_args.processor_kwargs
        )
    except Exception:
        processor = create_processor(model.config.model_type, **model_args.processor_kwargs)

    # Extract camera_keys_filter from processor
    camera_keys_filter = None
    if hasattr(processor, 'key_mapping') and 'images' in processor.key_mapping:
        if isinstance(processor.key_mapping['images'], dict):
            camera_keys_filter = list(processor.key_mapping['images'].values())
            if is_main:
                logging.info(f"Filtering camera keys to load: {camera_keys_filter}")

    # === Create dataset === #
    dataset = VlaDataset(
        robot_datasets=data_args.robot_datasets,
        seed=training_args.seed,
        per_sample_transform=getattr(processor, 'input_transforms', None),
        per_sample_transform_eval=getattr(processor, 'eval_transforms', None),
        camera_keys_filter=camera_keys_filter,
        video_resolution=data_args.video_resolution,
    )

    if is_main:
        logging.info(f"Output dir: {training_args.output_dir}")
        logging.info(f"dataset.num_frames={dataset.num_frames} ({format_big_number(dataset.num_frames)})")
        logging.info(f"dataset.num_episodes={dataset.num_episodes} ({format_big_number(dataset.num_episodes)})")

    # === Create trainer === #
    trainer = RobotTrainer(
        model=model,
        train_dataset=dataset,
        eval_dataset=dataset.eval_dataset,
        args=training_args,
        data_collator=processor,
        processing_class=processor,
    )

    # Remove default progress callback and add our own
    trainer.remove_callback(ProgressCallback)
    trainer.add_callback(LoggingProgressCallback())
    trainer.add_callback(ExtraInfoSaveCallback(data_args=data_args))

    if training_args.bema_enabled:
        logging.info(f"Using BEMA to update the model weights")
        trainer.add_callback(BEMACallback(**training_args.bema_kwargs))

    # === Train === #
    if is_main:
        trainer_logger = logging.getLogger("transformers.trainer")
        trainer_logger.setLevel(logging.INFO)
        trainer_logger.propagate = True
    trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)

    if is_main:
        logging.info(f"Training completed")

    # ---- Explicit cleanup to avoid hanging processes ----
    try:
        wandb.finish()
    except Exception:
        pass

    # Clean up DeepSpeed engine before process exit
    try:
        if hasattr(trainer, "model_wrapped") and hasattr(trainer.model_wrapped, "destroy"):
            trainer.model_wrapped.destroy()
    except Exception:
        pass
