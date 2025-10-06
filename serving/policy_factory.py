import logging
import pathlib
from typing import Any

import vla.datasets.lerobot_data.transforms as transforms
from vla.training.pretrained import get_policy_class
from serving import policy as _policy
from transformers import AutoModel

def create_trained_policy(
    checkpoint_dir: pathlib.Path | str,
    *,
    repack_transforms: transforms.Group | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
):
    """Create a policy from a trained checkpoint."""
    repack_transforms = repack_transforms or transforms.Group()
    logging.info("Loading model...")
    model = AutoModel.from_pretrained(checkpoint_dir)

    assets_dirs = pathlib.Path(checkpoint_dir) / "assets"
    norm_stats_path = assets_dirs / "astribot" / "norm_stats.json"
    data_config_factories = train_config.dataset
    data_config = None
    for data_config_factory in data_config_factories:
        if data_config_factory.type == "astribot":
            data_config = data_config_factory.create(norm_stats_path, policy_cfg)
            break
    if data_config is None:
        raise ValueError(f"Data config factory not found for type: astribot")
        
    if norm_stats is None:
        norm_stats = data_config.norm_stats

    return _policy.Policy(
        model,
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
    )


