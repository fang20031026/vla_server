import copy
import json
import logging
import os
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import BatchFeature, ProcessorMixin

from src.trainer.trainer import register_processor
from src.utils.BaseProcessor import BaseProcessor
from src.utils.normalize import save


@register_processor("rvqvae")
class RvqvaeProcessor(ProcessorMixin, BaseProcessor):
    """Processor for RVQ-VAE action tokenizer."""

    attributes: ClassVar[List[str]] = []

    def __init__(
        self,
        key_mapping: Dict[str, Any],
        action_valid_dim: Dict[str, Tuple[int, int]],
        action_max_dim: int = 32,
        action_mode: Literal["delta_so3", "delta_joints", "absolute"] = "delta_so3",
        action_delta_mask: Optional[Sequence[int]] = None,
        state_axis: Literal["base", "torso", "abstorso"] = "base",
        action_axis: Literal["self", "base", "torso"] = "self",
        normalization_mode: Literal["mean_std", "quantile", "none"] = "quantile",
        normalization_base_path: Optional[str] = None,
        normalization_stats_share: bool = True,
        drop_norm_range: Optional[List[Tuple[int, int]]] = None,
        phase: Literal["train", "eval"] = "train",
        **kwargs: Any,
    ) -> None:
        """Initialize RVQ_VAEProcessor.

        Args:
            key_mapping: Mapping from model keys to dataset keys
            action_valid_dim: Valid action dimension ranges per body part
            action_max_dim: Maximum action dimension after padding
            action_mode: Action mode (delta_so3, delta_joints, or absolute)
            action_delta_mask: Mask for delta actions
            state_axis: State axis reference frame
            action_axis: Action axis reference frame
            normalization_mode: Normalization mode
            normalization_base_path: Base path for normalization stats
            normalization_stats_share: Whether to use shared normalization stats
            drop_norm_range: Ranges to skip normalization (for SO3)
            phase: Training or evaluation phase
        """
        # Phase flag
        self.phase = phase
        self.key_mapping: Dict[str, Any] = copy.deepcopy(key_mapping)

        # Action configuration
        self.action_valid_dim: Dict[str, Tuple[int, int]] = copy.deepcopy(action_valid_dim)
        self.action_max_dim = action_max_dim
        self.action_mode = action_mode
        self.action_delta_mask = tuple(action_delta_mask) if action_delta_mask is not None else None
        self.state_axis = state_axis
        self.action_axis = action_axis

        # Normalization configuration
        self.normalization_mode = normalization_mode
        self.normalization_base_path = normalization_base_path
        self.normalization_stats_share = normalization_stats_share
        self.drop_norm_range = drop_norm_range

        # Load and process normalization stats
        self.normalization_stats = self._load_normalization_stats(
            self.normalization_mode,
            self.normalization_base_path,
        )

        # Apply drop_norm_range to skip normalization for SO3 dimensions
        if self.normalization_stats is not None and drop_norm_range:
            self._apply_drop_norm_range(drop_norm_range)

        # Build transform pipelines
        self.input_transforms = self.build_input_transforms()
        self.output_transforms = self.build_output_transforms()

        # Initialize ProcessorMixin
        super().__init__()

    # ---------- Convenience properties ----------
    @property
    def is_train(self) -> bool:
        """Return True if processor is in training phase."""
        return self.phase == "train"

    @property
    def init_config(self) -> Dict[str, Any]:
        """Return a JSON-serializable snapshot of the processor initialization config."""
        return {
            "key_mapping": self.key_mapping,
            "action_valid_dim": self.action_valid_dim,
            "action_max_dim": self.action_max_dim,
            "action_mode": self.action_mode,
            "action_delta_mask": list(self.action_delta_mask) if self.action_delta_mask is not None else None,
            "state_axis": self.state_axis,
            "action_axis": self.action_axis,
            "normalization_mode": self.normalization_mode,
            "normalization_base_path": self.normalization_base_path,
            "normalization_stats_share": self.normalization_stats_share,
            "drop_norm_range": self.drop_norm_range,
        }

    @classmethod
    def register_auto(cls) -> None:
        """Register this processor for AutoProcessor."""
        cls.register_for_auto_class("AutoProcessor")

    # ---------- Normalization helpers ----------
    def _apply_drop_norm_range(self, drop_norm_range: List[Tuple[int, int]]) -> None:
        """Apply drop_norm_range to set mean=0, std=1 for specified dimensions."""
        so3_slices = [slice(start, end) for start, end in drop_norm_range]

        for key in self.normalization_stats:
            stats = self.normalization_stats[key]
            if "actions" in stats:
                action_stats = stats["actions"]
                for sl in so3_slices:
                    action_stats.mean[..., sl] = 0.0
                    action_stats.std[..., sl] = 1.0

                logging.info(f"[{key}] Applied drop_norm_range, actions mean:\n{action_stats.mean}")
                logging.info(f"[{key}] Applied drop_norm_range, actions std:\n{action_stats.std}")

    # ---------- Saving / loading ----------
    def save_pretrained(self, save_directory: str, **kwargs: Any) -> None:
        """Save processor and normalization assets.

        This will create:
            - processor/processor_config.json
            - processor/norm_stats/ (if available)
        """
        save_directory = os.path.join(save_directory, "processor")
        os.makedirs(save_directory, exist_ok=True)

        # Prepare processor config
        config: Dict[str, Any] = copy.deepcopy(self.init_config)
        config["processor_class"] = self.__class__.__name__
        config["normalization_base_path"] = str(Path(save_directory) / "norm_stats")

        config_path = os.path.join(save_directory, "processor_config.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        logging.info(f"Processor config saved in {config_path}")

        # Save normalization stats
        if getattr(self, "normalization_stats", None):
            norms_root = Path(save_directory) / "norm_stats"
            norms_root.mkdir(parents=True, exist_ok=True)
            for group_name, stats_dict in self.normalization_stats.items():
                if not stats_dict:
                    continue
                group_dir = norms_root / group_name
                group_dir.mkdir(parents=True, exist_ok=True)
                save(group_dir, stats_dict, norm_name="norm_stats.json")
            logging.info(f"Normalization stats saved in {norms_root}")

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs: Any) -> "RVQ_VAEProcessor":
        """Load processor from a directory.

        Args:
            pretrained_model_name_or_path: Path or repository id.
            kwargs: Any initialization overrides, e.g. `phase="eval"`.

        Returns:
            A RVQ_VAEProcessor instance initialized from saved config.
        """
        processor_directory = os.path.join(pretrained_model_name_or_path, "processor")
        config_path = os.path.join(processor_directory, "processor_config.json")

        if not os.path.isfile(config_path):
            raise FileNotFoundError(
                f"RVQ_VAEProcessor config file not found at {config_path}. "
                "Make sure `save_pretrained` was called for this processor."
            )

        with open(config_path, "r", encoding="utf-8") as f:
            init_config: Dict[str, Any] = json.load(f)

        # Remove meta fields
        init_config.pop("processor_class", None)

        # Type restoration for tuples and sequences
        if "action_valid_dim" in init_config and isinstance(init_config["action_valid_dim"], dict):
            init_config["action_valid_dim"] = {
                k: tuple(v) for k, v in init_config["action_valid_dim"].items()
            }

        if "action_delta_mask" in init_config and init_config["action_delta_mask"] is not None:
            init_config["action_delta_mask"] = tuple(init_config["action_delta_mask"])

        if "drop_norm_range" in init_config and init_config["drop_norm_range"] is not None:
            init_config["drop_norm_range"] = [tuple(r) for r in init_config["drop_norm_range"]]

        # Force normalization_base_path to the internal saved location
        norms_root = Path(processor_directory) / "norm_stats"
        if norms_root.exists():
            init_config["normalization_base_path"] = str(norms_root)

        # Allow caller to override specific fields via kwargs
        allowed_override_keys = {"phase", "key_mapping", "normalization_base_path"}
        user_overrides = {k: v for k, v in kwargs.items() if k in allowed_override_keys}
        init_config.update(user_overrides)

        return cls(**init_config)

    # ---------- Transform pipelines ----------
    def build_input_transforms(self) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
        """Build the per-sample input transform pipeline."""
        state_key = self.key_mapping["state"]
        actions_key = self.key_mapping.get("actions")

        # Select and pad state / actions fields
        input_field_keys = [state_key]
        if self.is_train and actions_key is not None:
            input_field_keys.append(actions_key)

        select_pad_transform = self.create_select_pad_transform(
            field_keys=input_field_keys,
            action_valid_dim=self.action_valid_dim,
            action_max_dim=self.action_max_dim,
        )

        # Apply action-mode transform (delta / absolute / frame conversion)
        action_mode_transform = self.create_action_transform(
            mode="apply",
            state_key=state_key,
            actions_key=actions_key if self.is_train else None,
            action_mode=self.action_mode,
            action_delta_mask=self.action_delta_mask,
            state_axis=self.state_axis,
            action_axis=self.action_axis,
            action_valid_dim=self.action_valid_dim,
        )

        # Normalization (only for actions during training)
        norm_field_mapping: Dict[str, str] = {}
        if self.is_train and actions_key is not None:
            norm_field_mapping["actions"] = actions_key

        normalize_transform = self.create_normalize_transform(
            field_mapping=norm_field_mapping,
            normalization_stats=self.normalization_stats,
            normalization_stats_share=self.normalization_stats_share,
            mode=self.normalization_mode,
        )

        return self.compose_transforms([
            select_pad_transform,
            action_mode_transform,
            normalize_transform,
        ])

    def build_output_transforms(self) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
        """Build the output transform pipeline (unnorm → restore delta → remove padding)."""
        # 1) Unnormalize actions
        unnormalize_transform = self.create_unnormalize_transform(
            field_mapping={"actions": "actions"},
            normalization_stats=self.normalization_stats,
            normalization_stats_share=self.normalization_stats_share,
            mode=self.normalization_mode,
        )

        # 2) Restore delta actions to absolute space and reference frame
        restore_transform = self.create_action_transform(
            mode="restore",
            state_key="state",
            actions_key="actions",
            action_mode=self.action_mode,
            action_delta_mask=self.action_delta_mask,
            state_axis=self.state_axis,
            action_axis=self.action_axis,
            action_valid_dim=self.action_valid_dim,
        )

        # 3) Remove padded dimensions from actions
        remove_padding_transform = self.create_remove_padding_transform(
            field_keys=["actions"],
            action_valid_dim=self.action_valid_dim,
        )

        return self.compose_transforms([
            unnormalize_transform,
            restore_transform,
            remove_padding_transform,
        ])

    # ---------- Batch packing ----------
    def __call__(self, instances: Sequence[Dict[str, Any]]) -> BatchFeature:
        """Pack a list of transformed instances into a BatchFeature for the model.

        Note: instances are already transformed by VlaDataset via per_sample_transform.
        This method only performs batching (stacking tensors).
        """
        if not instances:
            raise ValueError("RVQ_VAEProcessor.__call__ received an empty instances list.")

        actions_key = self.key_mapping.get("actions")

        processed: Dict[str, Any] = {}

        # Actions tensor only in training phase
        if self.is_train and actions_key is not None:
            processed["actions"] = torch.stack(
                [inst[actions_key] for inst in instances], dim=0
            )

        return BatchFeature(data=processed)

    # ---------- Post-processing ----------
    def post_process(
        self,
        actions: torch.Tensor,
        state: np.ndarray | torch.Tensor,
        dataset_name: str,
    ) -> np.ndarray:
        """Restore model outputs to absolute action space and return numpy array."""
        if isinstance(state, np.ndarray):
            state = torch.from_numpy(state)

        output = {
            "actions": actions.cpu(),
            "state": state.float().cpu(),
            "dataset_name": dataset_name,
        }

        # Apply: unnormalize → restore delta → remove padding
        output = self.output_transforms(output)

        return output["actions"].cpu().numpy()
