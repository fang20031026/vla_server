import yaml
import logging
import argparse
from pathlib import Path
from accelerate import PartialState
from src.trainer.train import train
from src.utils.utils import init_logging

def parse_args():
    parser = argparse.ArgumentParser(description="VLA Training Script")
    parser.add_argument(
        "--config_path",
        type=str,
        required=True,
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

def main(args):
    # check if the process is the main process
    state = PartialState() 
    is_main = state.is_main_process
    config_path = args.config_path
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")
    task_name = config_file.stem

    with open(config_path, "r") as f:
        cfgs = yaml.safe_load(f)

    repo_root = Path(__file__).resolve().parent
    cfgs.setdefault("output_dir", str(repo_root / "outputs"))
    cfgs.setdefault("assets_base_dir", str(repo_root / "assets"))
    cfgs.setdefault("run_name", task_name)
    cfgs.setdefault("processor_kwargs", {})
    cfgs["processor_kwargs"].setdefault("normalization_base_path", str(repo_root / "assets"))
    cfgs["output_dir"] = f"{cfgs['output_dir']}/{task_name}"
    cfgs["logging_dir"] = cfgs["output_dir"]
    cfgs["assets_base_dir"] = f"{cfgs['assets_base_dir']}/{task_name}"
    cfgs["processor_kwargs"]["normalization_base_path"] = f"{cfgs['processor_kwargs']['normalization_base_path']}/{task_name}"

    # resume from checkpoint
    cfgs["resume_from_checkpoint"] = args.resume_from_checkpoint
    if args.resume_from_checkpoint == "latest":
        cfgs["resume_from_checkpoint"] = True
    
    # Extra trainer-managed logging on the main process
    if is_main:
        if cfgs["overwrite_output_dir"] and args.resume_from_checkpoint is None:
            log_file = Path(cfgs["logging_dir"]) / "training.log"
            if log_file.exists():
                log_file.unlink()
        init_logging(cfgs["logging_dir"])
        logging.info(f"exp_name: {task_name}")
    
    # train
    train(cfgs, is_main)

if __name__ == "__main__":
    args = parse_args()
    main(args)
