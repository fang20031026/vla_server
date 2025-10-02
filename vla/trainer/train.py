
from vla.trainer.vla_trainer import VlaTrainer
from transformers import TrainingArguments, HfArgumentParser
from vla.trainer.config import ModelArguments, DataArguments

def train(cfgs):
    
    # 1. models

    # 2. data

    # 3. training arguments
    training_args = TrainingArguments(

    )

    # 4. trainer
    trainer = VlaTrainer(
    )

    # 5. train
    trainer.train(resume_from_checkpoint=cfgs.resume_from_checkpoint)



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

def main():
    with open("configs/train/example.yaml", "r") as f:
        cfgs = yaml.load(f, Loader=yaml.FullLoader)

    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    train(model_args, data_args, training_args)


if __name__ == "__main__":
    main()