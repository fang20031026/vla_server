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

# def create_trained_policy(
#     checkpoint_dir: Path | str,
#     *,
#     repack_transforms: transforms.Group | None = None,
#     default_prompt: str | None = None,
#     norm_stats: dict[str, transforms.NormStats] | None = None,
# ):
#     """Create a policy from a trained checkpoint."""
#     repack_transforms = repack_transforms or transforms.Group()
#     logging.info("Loading model...")
#     model = AutoModel.from_pretrained(
#         checkpoint_dir,
#         attn_implementation="flash_attention_2",
#         torch_dtype=torch.bfloat16,
#         device_map="auto",
#     )
#     from vla.models.rdt2vq.processor_rdt2_vq import RDT2VQProcessorConfig, RDT2VQProcessor
#     config = RDT2VQProcessorConfig()
#     vlprocessor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", use_fast=True)
#     processor = RDT2VQProcessor(config=config, vlprocessor=vlprocessor)

#     with open(Path(checkpoint_dir) / "data_args" / "config.json", "r") as f:
#         data_args = json.load(f)["data_args"]
#         if data_args["skip_norm"]:
#             norm_stats_path = None
#         else:
#             norm_stats_path = Path(checkpoint_dir) / "data_args" / "assets" / "astribot" / "norm_stats.json"
#         for robot_dataset in data_args["robot_datasets"]:
#             if robot_dataset["type"] == "astribot":
#                 data_config = LerobotAstribotDataconfig(**robot_dataset).create(norm_stats_path=norm_stats_path, model=model.config)

#     if data_config is None:
#         raise ValueError(f"Data config factory not found for type: astribot")
        
#     if norm_stats is None:
#         norm_stats = data_config.norm_stats

#     return _policy.Policy(
#         model,
#         processor,
#         transforms=[
#             *repack_transforms.inputs,
#             transforms.InjectDefaultPrompt(default_prompt),
#             *data_config.data_transforms.inputs,
#             # transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm) if norm_stats is not None else None,
#             *data_config.model_transforms.inputs,
#         ],
#         output_transforms=[
#             *data_config.model_transforms.outputs,
#             # transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm) if norm_stats is not None else None,
#             *data_config.data_transforms.outputs,
#             *repack_transforms.outputs,
#         ],
#     )

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, AutoConfig

def create_trained_policy(
    checkpoint_dir: Path | str,
    *,
    repack_transforms: transforms.Group | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
):
    """Create a policy from a trained checkpoint."""
    repack_transforms = repack_transforms or transforms.Group()
    logging.info("Loading model...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "robotics-diffusion-transformer/RDT2-VQ",
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto"
    ).eval()
    model_config = AutoConfig.from_pretrained(checkpoint_dir)
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
    with open(Path(checkpoint_dir) / "data_args" / "config.json", "r") as f:
        data_args = json.load(f)["data_args"]
        if data_args["skip_norm"]:
            norm_stats_path = None
        else:
            norm_stats_path = Path(checkpoint_dir) / "data_args" / "assets" / "astribot" / "norm_stats.json"
        for robot_dataset in data_args["robot_datasets"]:
            if robot_dataset["type"] == "astribot":
                data_config = LerobotAstribotDataconfig(**robot_dataset).create(norm_stats_path=norm_stats_path, model=model_config)

    if data_config is None:
        raise ValueError(f"Data config factory not found for type: astribot")
        
    if norm_stats is None:
        norm_stats = data_config.norm_stats

    return _policy.Policy(
        model,
        processor,
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            # transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm) if norm_stats is not None else None,
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            # transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm) if norm_stats is not None else None,
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
    )