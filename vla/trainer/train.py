from ast import arg
import sys

import yaml
from pathlib import Path

from vla import models
from vla.trainer.vla_trainer import VlaTrainer
from transformers import (
    TrainingArguments, HfArgumentParser, AutoConfig, AutoModel
)
from vla.trainer.config import ModelArguments, DataArguments
from vla.datasets.dataset import VlaDataset
from torch.utils.data.dataloader import default_collate

def train(agrs):
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_dict(agrs)
    
    try:
        model = AutoModel.from_pretrained(model_args.model_name_or_path)
    except Exception as e:
        config = AutoConfig.for_model(model_type=model_args.model_name_or_path, **model_args.to_config_kwargs())
        model = AutoModel.from_config(config)

    # 2. data
    train_dataset = VlaDataset(robot_datasets=data_args.robot_datasets, assets_base_dir=data_args.assets_base_dir, model_config=model.config)
    # 3. training arguments

    from vla.models.rynnecvla.vlaprocessor import RynnecVlaProcessor
    vlaprocessor = RynnecVlaProcessor()
    import torch
    def collect_fn(examples):
        batch: Dict = {}
        for example in examples:
            input_ids, image_inputs, image_tok_pos = vlaprocessor(
                example["prompt"], example["images"], merge_size=2
            )
            example["image_inputs"] = image_inputs
            example["input_ids"] = input_ids
            example["pad_token_id"] = vlaprocessor.tokenizer.pad_token_id
            example["image_tok_pos"] = image_tok_pos

        example = examples[0]
        for k in example.keys():
            if k == "image_inputs" or k == "input_ids":
                continue
            batch[k] = default_collate([example[k] for example in examples])

        if "image_inputs" in example:
            keys_ref = set(example["image_inputs"].keys())
            batch_image_inputs: Dict[str, Dict[str, torch.Tensor]] = {}
            for cam_key in keys_ref:
                items = [example["image_inputs"][cam_key] for example in examples]

                device = items[0]["pixel_values"].device
                pixel_values = torch.cat([it["pixel_values"].to(device) for it in items], dim=0)
                grid_sizes   = torch.cat([it["grid_sizes"].to(device) for it in items], dim=0)
                merge_sizes  = torch.cat([it["merge_sizes"].to(device) for it in items], dim=0)
                batch_image_inputs[cam_key] = {
                    "pixel_values": pixel_values.contiguous(),
                    "grid_sizes": grid_sizes.contiguous(),
                    "merge_sizes": merge_sizes.contiguous(),
                }

            batch["image_inputs"] = batch_image_inputs
        
        input_ids = [example["input_ids"] for example in examples]
        padding_value = examples[0]["pad_token_id"]
        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=padding_value)
        batch["tokenized_prompt"] = input_ids
        batch["tokenized_prompt_mask"] = input_ids.ne(padding_value)

        return batch

    # 4. trainer
    trainer = VlaTrainer(
        model=model,
        train_dataset=train_dataset,
        args=training_args,
        data_collator=collect_fn,
    )

    # 5. train
    trainer.train()


def main(config_path):
    task_name = Path(config_path).stem
    print(f"Task name: {task_name}")
    
    with open(config_path, "r") as f:
        cfgs = yaml.safe_load(f)

    repo_root = Path(__file__).resolve().parents[2]
    cfgs.setdefault("output_dir", str(repo_root / "outputs"))
    cfgs.setdefault("assets_base_dir", str(repo_root / "assets"))
    cfgs["output_dir"] = f"{cfgs['output_dir']}/{task_name}"
    cfgs["logging_dir"] = cfgs["output_dir"]
    cfgs["assets_base_dir"] = f"{cfgs['assets_base_dir']}/{task_name}"
    
    train(cfgs)

if __name__ == "__main__":
    main(sys.argv[1])