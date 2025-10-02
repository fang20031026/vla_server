import sys
import yaml
from pathlib import Path

from vla import models
from vla.trainer.vla_trainer import VlaTrainer
from transformers import (
    TrainingArguments, HfArgumentParser, AutoConfig, AutoModel
)
from vla.trainer.config import ModelArguments, DataArguments


def train(agrs):
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses(agrs)
    # 1. models
    try:
        model = AutoModel.from_pretrained(model_args.model_name_or_path)
    except Exception as e:
        config = AutoConfig.for_model(model_type=model_args.model_name_or_path, **model_args.to_config_kwargs())
        model = AutoModel.from_config(config)

    # 2. data

    # 3. training arguments
    
    # 4. trainer
    trainer = VlaTrainer(
    )

    # 5. train
    # trainer.train(resume_from_checkpoint=cfgs.resume_from_checkpoint)



def dict_to_cli(d):
    """把 YAML 的扁平 key→value 转成 ['--k', 'v', ...] 列表。
       简单场景够用：标量、列表、布尔值。"""
    args = []
    for k, v in d.items():
        k = k.replace("_", "-")  # 可选：支持 --per-device-train-batch-size 这类写法
        if isinstance(v, bool):
            args += [f"--{k}", str(v).lower()]
        elif isinstance(v, (list, tuple)):
            args += [f"--{k}"] + [str(x) for x in v]
        else:
            args += [f"--{k}", str(v)]
    return args

def main(config_path):
    task_name = Path(config_path).stem
    print(f"Task name: {task_name}")
    
    with open(config_path, "r") as f:
        cfgs = yaml.load(f, Loader=yaml.FullLoader)

    repo_root = Path(__file__).resolve().parents[2]
    cfgs.setdefault("output_dir", str(repo_root / "outputs"))
    cfgs["output_dir"] = f"{cfgs['output_dir']}/{task_name}"

    args = dict_to_cli(cfgs)
    train(args)

if __name__ == "__main__":
    main(sys.argv[1])