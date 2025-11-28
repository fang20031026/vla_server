import os
import torch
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

from vla.models import ensure_model_registered
from vla.datasets import VlaDataset
from vla.utils.utils import format_big_number, WarningFilter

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
    # temp use factory to create processor
    if is_main:
        logging.info(f"Creating processor")
    processor = create_processor(model.config.model_type, **model_args.processor_kwargs)
    processor_init_args = getattr(processor, "_init_args", None)
    # try:
    #     processor = AutoProcessor.from_pretrained(model_args.processor_name_or_path, **model_args.processor_kwargs)
    # except Exception as e:
    #     processor = None

    # === create image transforms for dataset === #
    # Get image_transforms from processor (created during processor initialization)
    image_transforms = processor.image_transforms
    if is_main:
        if image_transforms is not None:
            logging.info(f"Using image_transforms from processor for parallel dataset processing")
        else:
            logging.info(f"No image_transforms, images will be processed in collate_fn")

    # === create dataset === #
    dataset = VlaDataset(
        robot_datasets=data_args.robot_datasets,
        seed=training_args.seed,
        image_transforms=image_transforms,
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
    )
    
    # remove default progress callback and add our own
    trainer.remove_callback(ProgressCallback)
    trainer.add_callback(LoggingProgressCallback())
    trainer.add_callback(ExtraInfoSaveCallback(
        data_args=data_args,
        processor_args=processor_init_args if processor_init_args is not None else {**model_args.processor_kwargs},
    ))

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