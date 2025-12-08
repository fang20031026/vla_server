import os
import torch
import wandb
import logging

from transformers import (
    HfArgumentParser,
    AutoConfig,
    AutoModel,
    AutoProcessor
)
from transformers.utils import logging as hf_logging
from transformers.trainer_callback import ProgressCallback

from . import (
    DataArguments,
    ModelArguments,
    CustomTrainingArguments,
    ExtraInfoSaveCallback,
    LoggingProgressCallback,
    BEMACallback,
    create_processor,
    VlaTrainer,
)

from src.models import ensure_model_registered
from src.datasets import VlaDataset
from src.utils.utils import format_big_number, WarningFilter

from datasets import disable_caching
disable_caching()

logging.getLogger().addFilter(WarningFilter())

def train(cfgs, is_main):
    # prepare args for model, data and training
    parser = HfArgumentParser((ModelArguments, DataArguments, CustomTrainingArguments))
    model_args, data_args, training_args = parser.parse_dict(cfgs)

    # register model type
    ensure_model_registered(model_args.model_name_or_path)

    # === create model === #
    # choose dtype when flash attention requested
    use_flash2 = (model_args.attn_implementation == "flash_attention_2")
    dtype = torch.bfloat16 if use_flash2 else None
    if os.path.exists(model_args.model_name_or_path):
        # load config from pretrained path 
        config = AutoConfig.from_pretrained(
            model_args.model_name_or_path,
            **model_args.to_config_kwargs(),
        )
        # load model from pretrained path
        model = AutoModel.from_pretrained(
            model_args.model_name_or_path,
            config=config,
            attn_implementation=model_args.attn_implementation,
            torch_dtype=dtype
        )

        if is_main:
            logging.info(f"Loaded model from {model_args.model_name_or_path}")
    else:
        # create model from config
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
    # === create model === #
    
    # === create processor === #
    if is_main:
        logging.info(f"Creating processor")
    try:
        processor = AutoProcessor.from_pretrained(
            model_args.model_name_or_path,
            **model_args.processor_kwargs
        )
    except Exception:
        processor = create_processor(model.config.model_type, **model_args.processor_kwargs)

    # === create per-sample transforms for dataset === #
    # Build per-sample transform pipeline from processor
    input_transforms = processor.input_transforms
    if is_main:
        if input_transforms is not None:
            logging.info(f"Using input_transforms from processor for parallel dataset processing")
        else:
            logging.info(f"No input_transforms, data will be processed in collate_fn")

    # Extract camera_keys_filter from processor
    camera_keys_filter = None
    if hasattr(processor, 'key_mapping') and 'images' in processor.key_mapping:
        if isinstance(processor.key_mapping['images'], dict):
            camera_keys_filter = list(processor.key_mapping['images'].values())
            if is_main:
                logging.info(f"Filtering camera keys to load: {camera_keys_filter}")

    # === create dataset === #
    dataset = VlaDataset(
        robot_datasets=data_args.robot_datasets,
        seed=training_args.seed,
        per_sample_transform=input_transforms,
        camera_keys_filter=camera_keys_filter,
        video_resolution=data_args.video_resolution,
    )
    
    if is_main:
        hf_logging.set_verbosity_info()
        hf_logging.disable_default_handler()
        hf_logging.enable_propagation()
        logging.info(f"Output dir: {training_args.output_dir}")
        logging.info(f"training_args.max_steps={training_args.max_steps} ({format_big_number(training_args.max_steps)})")
        logging.info(f"dataset.num_frames={dataset.num_frames} ({format_big_number(dataset.num_frames)})")
        logging.info(f"dataset.num_episodes={dataset.num_episodes} ({format_big_number(dataset.num_episodes)})")

    # === create trainer === #
    trainer = VlaTrainer(
        model=model,
        train_dataset=dataset,
        eval_dataset=dataset.eval_dataset,
        args=training_args,
        data_collator=processor,
        processing_class=processor,
    )
    
    # remove default progress callback and add our own
    trainer.remove_callback(ProgressCallback)
    trainer.add_callback(LoggingProgressCallback())
    trainer.add_callback(ExtraInfoSaveCallback(data_args=data_args))

    if training_args.bema_enabled:
        logging.info(f"Using BEMA to update the model weights")
        trainer.add_callback(BEMACallback(**training_args.bema_kwargs))

    # === train === #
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

    # Release dataloader references to allow worker shutdown
    try:
        trainer._train_dataloader = None
        trainer._eval_dataloader = None
    except Exception:
        pass

    # If using accelerate internally
    if hasattr(trainer, "accelerator"):
        try:
            trainer.accelerator.wait_for_everyone()
            trainer.accelerator.free_memory()
        except Exception:
            pass

    # Destroy process group explicitly
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        try:
            torch.distributed.barrier()
        except Exception:
            pass
        torch.distributed.destroy_process_group()