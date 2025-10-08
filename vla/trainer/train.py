import sys
import argparse

import yaml
from pathlib import Path

from vla import models
from vla.trainer.vla_trainer import VlaTrainer
from vla.trainer.callbacks import DataArgsSaveCallback
from transformers import (
    TrainingArguments, HfArgumentParser, AutoConfig, AutoModel, AutoProcessor
)
from vla.trainer.config import DataArguments, ModelArguments
from vla.datasets import VlaDataset, TransformedDataset
import vla.datasets.lerobot_dataset.transforms as _transforms
from vla.utils.utils import init_logging

def train(cfgs):
    # 1. args
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_dict(cfgs)

    # 2. model
    try:
        model = AutoModel.from_pretrained(model_args.model_name_or_path)
    except Exception as e:
        config = AutoConfig.for_model(model_type=model_args.model_name_or_path, **model_args.to_config_kwargs())
        model = AutoModel.from_config(config)
    
    # 3. processor
    # from third_parts.rynnec.model.videollama3_encoder import Videollama3ImageProcessor
    # from transformers import AutoTokenizer
    # from vla.models.rynnecvla.processor_rynnec_with_expert import RynnecVlaProcessorConfig, RynnecVlaProcessor
    # image_processor = Videollama3ImageProcessor.from_pretrained("DAMO-NLP-SG/VL3-SigLIP-NaViT")
    # tokenizer = AutoTokenizer.from_pretrained("DAMO-NLP-SG/VideoLLaMA3-2B-Image", use_fast=True)
    # config = RynnecVlaProcessorConfig()
    # processor = RynnecVlaProcessor(image_processor=image_processor, tokenizer=tokenizer, config=config)
    from vla.models.rdt2.processor_rdt2_vq import RDT2VQProcessorConfig, RDT2VQProcessor
    from vla.models.rdt2.vqvae.multivqvae import MultiVQVAE
    from vla.models.rdt2.normalizer import LinearNormalizer
    config = RDT2VQProcessorConfig()
    vlprocessor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", use_fast=True)
    action_tokenizer = MultiVQVAE.from_pretrained("robotics-diffusion-transformer/RVQActionTokenizer")
    normalizer = LinearNormalizer.load(model_args.processor_kwargs["normalizer_path"])
    processor = RDT2VQProcessor(config=config, vlprocessor=vlprocessor, action_tokenizer=action_tokenizer, normalizer=normalizer)
    # try:
    #     processor = AutoProcessor.from_pretrained(model_args.processor_name_or_path, **model_args.processor_kwargs)
    # except Exception as e:
    #     processor = None

    # 4. data
    train_dataset=VlaDataset(
        robot_datasets=data_args.robot_datasets,
        assets_base_dir=data_args.assets_base_dir,
        skip_norm=data_args.skip_norm,
        model_config=model.config
    )
    # train_dataset = TransformedDataset(
    #     dataset=VlaDataset(
    #         robot_datasets=data_args.robot_datasets,
    #         assets_base_dir=data_args.assets_base_dir,
    #         skip_norm=data_args.skip_norm,
    #         model_config=model.config
    #     ),
    #     transforms=[_transforms.ProcessorInput(processor)]
    # )

    # 5. trainer
    trainer = VlaTrainer(
        model=model,
        train_dataset=train_dataset,
        args=training_args,
        data_collator=processor,
    )
    
    # 6. callback
    trainer.add_callback(DataArgsSaveCallback(
        data_args=data_args,
    ))
    
    # 8. train
    trainer.train()


def main(args):

    config_path = args.config_path
    task_name = Path(config_path).stem
    print(f"Task name: {task_name}")
    
    with open(config_path, "r") as f:
        cfgs = yaml.safe_load(f)

    repo_root = Path(__file__).resolve().parents[2]
    cfgs.setdefault("output_dir", str(repo_root / "outputs"))
    cfgs.setdefault("assets_base_dir", str(repo_root / "assets"))
    cfgs.setdefault("run_name", task_name)
    cfgs["output_dir"] = f"{cfgs['output_dir']}/{task_name}"
    cfgs["logging_dir"] = cfgs["output_dir"]
    cfgs["assets_base_dir"] = f"{cfgs['assets_base_dir']}/{task_name}"
    
    # resume from checkpoint
    cfgs["resume_from_checkpoint"] = args.resume_from_checkpoint
    if args.resume_from_checkpoint == "latest":
        cfgs["resume_from_checkpoint"] = True
    
    # logging
    init_logging(cfgs["logging_dir"])
    
    # train
    train(cfgs)


def parse_args():
    parser = argparse.ArgumentParser(description="VLA Training Script")
    parser.add_argument(
        "--config_path", 
        type=str, 
        help="Path to the training configuration YAML file"
    )

    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    main(args)