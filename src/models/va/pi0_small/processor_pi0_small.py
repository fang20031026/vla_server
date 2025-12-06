import torch
import numpy as np
from typing import Sequence, Dict, List, Any, Literal, Optional, Callable

from transformers import ProcessorMixin, BatchFeature

from src.utils.BaseProcessor import (
    BaseProcessor,
    _DEFAULT_IMAGE_AUGMENTATION,
    _DEFAULT_KEY_MAPPING,
    _DEFAULT_VALID_ACTION,
)
from src.trainer.vla_trainer import register_processor

@register_processor("pi0_small")
class Pi0SmallProcessor(ProcessorMixin, BaseProcessor):
    def __init__(
        self,
        key_mapping: Optional[dict] = None,
        image_resolution: dict[str, (int, int)] = {"head": (224, 224), "left wrist": (224, 224), "right wrist": (224, 224)},
        image_augmentation: dict[str, dict[str, Any]] = _DEFAULT_IMAGE_AUGMENTATION,
        max_action_dim: int = 32,
        valid_action: dict[str, (int, int)] = _DEFAULT_VALID_ACTION,
        action_mode: Literal["delta_so3", "delta_joints", "absolute"] = "delta_so3",
        delta_action_mask: Sequence[int] | None = None,
        state_axis: Literal["base", "torso"] = "base",
        action_axis: Literal["self", "state"] = "self",
        normalization_mode: Literal["mean_std", "quantile", "none"] = "quantile",
        normalization_base_path: str = None,
        normalization_dataset_names: List[str] = ["astribot"],
        share_normalization_stats: bool = False,
        phase: Literal["train", "eval"] = "train",
        **kwargs):
        self.phase = phase
        self.key_mapping = key_mapping if key_mapping is not None else _DEFAULT_KEY_MAPPING
        # image processing
        self.image_resolution = image_resolution
        self.image_augmentation = image_augmentation

        # action mode processing
        self.max_action_dim = max_action_dim
        self.valid_action = valid_action
        self.valid_action_dim = sum(max(0, end - start) for start, end in self.valid_action.values())
        self.action_mode = action_mode
        self.delta_action_mask = tuple(delta_action_mask) if delta_action_mask is not None else None
        self.state_axis = state_axis
        self.action_axis = action_axis
        self._last_instances: Sequence[Dict] | None = None
        self._last_state_batch: np.ndarray | None = None

        # normalization processing
        if normalization_mode not in {"mean_std", "quantile", "none"}:
            raise ValueError(f"Unsupported normalization_mode: {normalization_mode}. Expected one of {'mean_std', 'quantile', 'none'}.")
        self.normalization_mode = normalization_mode
        self.normalization_dataset_names = normalization_dataset_names
        self.share_normalization_stats = share_normalization_stats
        if normalization_mode == "none":
            self.normalization_stats = None
            self._shared_stats = None
        else:
            self.normalization_stats = self._load_normalization_stats(
                normalization_base_path,
                normalization_dataset_names,
                share_normalization_stats,
            )
            self._shared_stats = self.normalization_stats.get("share_norm") if share_normalization_stats else None

    def build_input_transforms(self) -> Callable:
        """Build the complete per-sample transform pipeline."""
        # Create image transform
        image_transform = self.create_image_transform(
            images_mapping=self.key_mapping["images"],
            image_resolution=self.image_resolution,
            image_augmentation=self.image_augmentation,
            phase=self.phase,
            rescale_to_minus_one_one=True,
        )

        # Create state and action selection and padding transform
        select_pad_transform = self.create_select_pad_transform(
            field_keys=[self.key_mapping["state"], self.key_mapping["actions"]],
            valid_action=self.valid_action,
            max_action_dim=self.max_action_dim,
        )

        # Create action mode transform (delta/absolute conversion)
        action_mode_transform = self.create_action_mode_transform(
            state_key=self.key_mapping["state"],
            actions_key=self.key_mapping["actions"],
            action_mode=self.action_mode,
            delta_action_mask=self.delta_action_mask,
            state_axis=self.state_axis,
            action_axis=self.action_axis,
            valid_action=self.valid_action,
        )

        # Compose all transforms
        transforms = [
            image_transform,
            select_pad_transform,
            action_mode_transform,
        ]
        return self.compose_transforms(transforms)

    @classmethod
    def register_auto(cls):
        cls.register_for_auto_class("AutoProcessor")


    def __call__(self, instances: Sequence[Dict]) -> BatchFeature:
        processed = {}
        first_instance = instances[0]
        ## repack the data according to the key mapping ###
        state_key = self.key_mapping["state"]
        actions_key = self.key_mapping["actions"]
        images_key = dict(self.key_mapping["images"])
        reverse_images_key = {v: k for k, v in images_key.items()}

        ### State and actions are already processed in per-sample transform ###
        # (selection, padding, and action mode transformation are done)
        state_batch = torch.stack([instance[state_key] for instance in instances], dim=0)

        if self.phase == "train":
            actions_batch = torch.stack([instance[actions_key] for instance in instances], dim=0)
        elif self.phase == "eval":
            if not self.share_normalization_stats:
                self._last_instances = instances
            self._last_state_batch = state_batch.cpu().numpy()

        ### normalize state and actions ###
        normalized_state_batch = self._normalize_field_batch(
            state_batch.cpu().numpy(),
            "state",
            instances,
            stats_map=self.normalization_stats,
            shared_stats=self._shared_stats,
            mode=self.normalization_mode,
        )
        processed["state"] = torch.from_numpy(normalized_state_batch.astype(np.float32, copy=False))

        if self.phase == "train":
            normalized_actions_batch = self._normalize_field_batch(
                actions_batch.cpu().numpy(),
                "actions",
                instances,
                stats_map=self.normalization_stats,
                shared_stats=self._shared_stats,
                mode=self.normalization_mode,
            )
            processed["actions"] = torch.from_numpy(normalized_actions_batch.astype(np.float32, copy=False))
        
        processed["images"], processed["image_masks"] = [], []

        for key in first_instance.keys():
            ### process images ###
            if key in reverse_images_key:
                canonical_key = reverse_images_key[key]
                # Images from dataset are torch.Tensor (C, H, W) in [0, 1] (already resized, padded, augmented)
                # Images from inference are np.ndarray, need to handle both
                image_batch = torch.stack([
                    torch.from_numpy(np.array(img, copy=True)) if isinstance(img, np.ndarray) else img
                    for img in (instance[key] for instance in instances)
                ], dim=0)

                # Only apply normalization: [0, 1] -> [-1, 1]
                normalized_image = image_batch * 2 - 1
                processed["images"].append(normalized_image)
                processed["image_masks"].append(torch.ones(len(instances), dtype=torch.bool))
                images_key.pop(canonical_key, None)
                reverse_images_key.pop(key, None)

        ### append remaining images keys to the processed dictionary ###
        for canonical_key in list(images_key.keys()):
            target_size = self.image_resolution.get(
                canonical_key,
                self.image_resolution.get("default", (224, 224)),
            )
            target_h, target_w = target_size
            placeholder = torch.zeros(
                (len(instances), 3, target_h, target_w),
                dtype=torch.float32,
            )
            placeholder = placeholder * 2 - 1
            processed["images"].append(placeholder)
            processed["image_masks"].append(torch.zeros(len(instances), dtype=torch.bool))
            
        return BatchFeature(data=processed)

    def post_process(self, actions: torch.Tensor) -> np.ndarray:
        actions_np = actions.detach().cpu().numpy()

        ### unnormalize actions ###
        if self.normalization_mode != "none" and self.normalization_stats is not None:
            actions_np = self._unnormalize_actions_batch(
                actions_np,
                self._last_instances or [],
                stats_map=self.normalization_stats,
                shared_stats=self._shared_stats,
                mode=self.normalization_mode,
            )

#         ### convert actions to the desired coordinate frame ###
#         if self._action_transform is not None:
#             if self._last_state_batch is None:
#                 raise ValueError("Cannot restore actions to base coordinate frame: missing state information. Please provide `state` field when calling the processor in inference mode.")
#             actions_np = self._action_transform.restore(
#                 self._last_state_batch,
#                 actions_np,
#             )
# 
#         ### remove padding dimensions ###
        if self.valid_action_dim < actions_np.shape[-1]:
            actions_np = actions_np[..., : self.valid_action_dim]

        return actions_np