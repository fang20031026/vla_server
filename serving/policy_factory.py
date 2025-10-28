import logging
from pathlib import Path
from typing import Any
from vla import models
import torch
import json
import vla.datasets.lerobot_dataset.transforms as transforms
from serving import policy as _policy
from transformers import AutoModel, AutoProcessor
from vla.datasets.lerobot_dataset.config import LerobotAstribotDataconfig
from vla.trainer.processor_factory import get_processor

def create_trained_policy(
    checkpoint_dir: Path | str,
    *,
    attn_implementation: str = "flash_attention_2",
    repack_transforms: transforms.Group | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
):
    """Create a policy from a trained checkpoint."""
    repack_transforms = repack_transforms or transforms.Group()
    logging.info("Loading model...")
    model = AutoModel.from_pretrained(
        checkpoint_dir,
        attn_implementation=attn_implementation,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    
    with open(Path(checkpoint_dir) / "extra_args" / "config.json", "r") as f:
        extra_args = json.load(f)
        data_args = extra_args["data_args"]
        processor_args = extra_args["processor_args"] if extra_args["processor_args"] is not None else {}
        if data_args["skip_norm"]:
            norm_stats_path = None
        else:
            norm_stats_path = Path(checkpoint_dir) / "extra_args" / "assets" / "astribot" / "norm_stats.json"
        for robot_dataset in data_args["robot_datasets"]:
            if robot_dataset["type"] == "astribot":
                data_config = LerobotAstribotDataconfig(**robot_dataset).create(norm_stats_path=norm_stats_path, model=model.config)

    if data_config is None:
        raise ValueError(f"Data config factory not found for type: astribot")
        
    if norm_stats is None:
        norm_stats = data_config.norm_stats

    processor = get_processor(model_type=model.config.model_type, **processor_args)
    
    input_transforms = [
        *repack_transforms.inputs,
        transforms.InjectDefaultPrompt(default_prompt),
        *data_config.data_transforms.inputs,
        transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
        *data_config.model_transforms.inputs,
    ]

    output_transforms = [
        *data_config.model_transforms.outputs,
        transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
        *data_config.data_transforms.outputs,
        *repack_transforms.outputs,
    ]

    return _policy.Policy(
        model,
        processor,
        transforms=input_transforms,
        output_transforms=output_transforms,
    )
