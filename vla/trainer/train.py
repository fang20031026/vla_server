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


def train(agrs):
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_dict(agrs)
    # 1. models
    try:
        model = AutoModel.from_pretrained(model_args.model_name_or_path)
    except Exception as e:
        config = AutoConfig.for_model(model_type=model_args.model_name_or_path, **model_args.to_config_kwargs())
        model = AutoModel.from_config(config)

    # 2. data
    import ipdb; ipdb.set_trace()
    train_dataset = VlaDataset(robot_datasets=data_args.robot_datasets, model_config=model.config)
    # 3. training arguments

    # 4. trainer
    trainer = VlaTrainer(
        model=model,
        train_dataset=train_dataset,
        training_args=training_args,
    )

    # 5. train
    trainer.train()


def main(config_path):
    task_name = Path(config_path).stem
    print(f"Task name: {task_name}")
    
    with open(config_path, "r") as f:
        cfgs = yaml.load(f, Loader=yaml.FullLoader)

    repo_root = Path(__file__).resolve().parents[2]
    cfgs.setdefault("output_dir", str(repo_root / "outputs"))
    cfgs.setdefault("assets_base_dir", str(repo_root / "assets"))
    cfgs["output_dir"] = f"{cfgs['output_dir']}/{task_name}"
    cfgs["assets_base_dir"] = f"{cfgs['assets_base_dir']}/{task_name}"
    
    train(cfgs)

if __name__ == "__main__":
    main(sys.argv[1])