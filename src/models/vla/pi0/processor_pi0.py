import os
import json
import copy
import logging
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
)

import torch
import numpy as np
from pathlib import Path
from transformers import BatchFeature, GemmaTokenizer, ProcessorMixin

from src.trainer.vla_trainer import register_processor
from src.utils.BaseProcessor import BaseProcessor
from src.utils.normalize import save, load

@register_processor("pi0")
class Pi0Processor(ProcessorMixin, BaseProcessor):
    """Processor for Pi0 VLA policies."""
    attributes: ClassVar[List[str]] = ["tokenizer"]
    tokenizer_class: str = "GemmaTokenizer"

    def __init__(
        self,
        key_mapping: Dict[str, Any],
        image_resolution: Dict[str, Tuple[int, int]],
        image_augmentation: Dict[str, Dict[str, Any]],
        action_valid_dim: Dict[str, Tuple[int, int]],
        action_max_dim: int = 32,
        action_mode: Literal["delta_so3", "delta_joints", "absolute"] = "delta_so3",
        action_delta_mask: Optional[Sequence[int]] = None,
        action_axis: Literal["self", "base", "torso"] = "self",
        state_axis: Literal["base", "torso", "abstorso"] = "base",
        normalization_mode: Literal["mean_std", "quantile", "none"] = "none",
        normalization_base_path: Optional[str] = None,
        normalization_stats_share: bool = True,
        advantage_use: bool = False,
        advantage_threshold: float = 0.0,
        advantage_dropout: float = 0.3,
        max_token_length: int = 48,
        tokenizer: Optional[GemmaTokenizer] = None,
        phase: Literal["train", "eval"] = "train",
        **kwargs: Any,
    ) -> None:
        # Phase flag
        self.phase = phase
        self.key_mapping: Dict[str, Any] = copy.deepcopy(key_mapping)

        # Image configuration
        self.image_resolution: Dict[str, Tuple[int, int]] = copy.deepcopy(image_resolution)
        self.image_augmentation: Dict[str, Dict[str, Any]] = copy.deepcopy(image_augmentation)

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
        self.normalization_stats = self._load_normalization_stats(
            self.normalization_mode,
            self.normalization_base_path,
        )

        # Advantage-based filtering for prompts
        self.advantage_use = advantage_use
        self.advantage_threshold = advantage_threshold
        self.advantage_dropout = advantage_dropout

        # Text tokenization
        self.max_token_length = max_token_length
        if tokenizer is None:
            tokenizer = GemmaTokenizer.from_pretrained("google/paligemma-3b-pt-224")

        # Build transform pipelines
        self.input_transforms = self.build_input_transforms()
        self.output_transforms = self.build_output_transforms()

        # Initialize ProcessorMixin / BaseProcessor
        super().__init__(tokenizer)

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
            "image_resolution": self.image_resolution,
            "image_augmentation": self.image_augmentation,
            "action_valid_dim": self.action_valid_dim,
            "action_max_dim": self.action_max_dim,
            "action_mode": self.action_mode,
            "action_delta_mask": list(self.action_delta_mask) if self.action_delta_mask is not None else None,
            "state_axis": self.state_axis,
            "action_axis": self.action_axis,
            "normalization_mode": self.normalization_mode,
            "normalization_base_path": self.normalization_base_path,
            "normalization_stats_share": self.normalization_stats_share,
            "advantage_use": self.advantage_use,
            "advantage_threshold": self.advantage_threshold,
            "advantage_dropout": self.advantage_dropout,
            "max_token_length": self.max_token_length,
        }

    @classmethod
    def register_auto(cls) -> None:
        """Register this processor for AutoProcessor."""
        cls.register_for_auto_class("AutoProcessor")

    # ---------- Saving / loading ----------
    def save_pretrained(self, save_directory: str, **kwargs: Any) -> None:
        """Save processor, tokenizer, and normalization assets.

        This will create:
            - processor/processor_config.json
            - processor/normalization_stats.json (if available)
            - tokenizer files under processor/
        """
        save_directory = os.path.join(save_directory, "processor")
        os.makedirs(save_directory, exist_ok=True)

        # Save tokenizer (GemmaTokenizer)
        if getattr(self, "tokenizer", None) is not None:
            self.tokenizer.save_pretrained(save_directory)

        # Prepare processor config
        config: Dict[str, Any] = copy.deepcopy(self.init_config)
        config["processor_class"] = self.__class__.__name__
        config["tokenizer_class"] = self.tokenizer.__class__.__name__ if getattr(self, "tokenizer", None) is not None else None
        # Optional: store internal norm path hint for easier loading
        config["normalization_base_path"] = str(Path(save_directory) / "norm_stats")

        config_path = os.path.join(save_directory, "processor_config.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        logging.info(f"processor config file saved in {save_directory}/processor_config.json")

        # Save normalization stats (nested dict)
        if getattr(self, "normalization_stats", None):
            norms_root = Path(save_directory) / "norm_stats"
            norms_root.mkdir(parents=True, exist_ok=True)
            for group_name, stats_dict in self.normalization_stats.items():
                if not stats_dict:
                    continue
                group_dir = norms_root / group_name
                group_dir.mkdir(parents=True, exist_ok=True)
                save(group_dir, stats_dict, norm_name="norm_stats.json")
            logging.info(f"normalization stats saved in {save_directory}/norm_stats/")

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs: Any) -> "Pi0Processor":
        """Load processor and tokenizer from a directory.

        Args:
            pretrained_model_name_or_path: Path or repository id.
            kwargs: Any initialization overrides, e.g. `phase="eval"`,
                `normalization_base_path="..."`, etc.

        Returns:
            A Pi0Processor instance initialized from saved config.
        """
        # Load processor config
        processor_directory = os.path.join(pretrained_model_name_or_path, "processor")
        config_path = os.path.join(processor_directory, "processor_config.json")
        if not os.path.isfile(config_path):
            raise FileNotFoundError(
                f"Pi0Processor config file not found at {config_path}. "
                "Make sure `save_pretrained` was called for this processor."
            )

        with open(config_path, "r", encoding="utf-8") as f:
            init_config: Dict[str, Any] = json.load(f)

        # Remove meta fields
        init_config.pop("processor_class", None)
        init_config.pop("tokenizer_class", None)

        # Type restoration for tuples and sequences
        if "image_resolution" in init_config and isinstance(init_config["image_resolution"], dict):
            init_config["image_resolution"] = {
                k: tuple(v) for k, v in init_config["image_resolution"].items()
            }

        if "action_valid_dim" in init_config and isinstance(init_config["action_valid_dim"], dict):
            init_config["action_valid_dim"] = {
                k: tuple(v) for k, v in init_config["action_valid_dim"].items()
            }

        if "action_delta_mask" in init_config and init_config["action_delta_mask"] is not None:
            init_config["action_delta_mask"] = tuple(init_config["action_delta_mask"])

        # Load tokenizer unless explicitly provided
        tokenizer = kwargs.pop("tokenizer", None)
        if tokenizer is None:
            tokenizer = GemmaTokenizer.from_pretrained(processor_directory)

        # Force normalization_base_path to the internal saved location
        norms_root = Path(processor_directory) / "norm_stats"
        if norms_root.exists():
            init_config["normalization_base_path"] = str(norms_root)

        # Allow caller to override any init_config field via kwargs
        allowed_override_keys = {
            "phase",
            "key_mapping",
            "normalization_base_path",
            "advantage_use",
            "max_token_length",
        }
        user_overrides = {k: v for k, v in kwargs.items() if k in allowed_override_keys}
        init_config.update(user_overrides)

        return cls(tokenizer=tokenizer, **init_config)

    # ---------- Transform pipelines ----------
    def build_input_transforms(self) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
        """Build the per-sample input transform pipeline."""

        state_key = self.key_mapping["state"]
        actions_key = self.key_mapping.get("actions")

        # Image transform (resize, augmentation, normalization)
        image_transform = self.create_image_transform(
            images_mapping=self.key_mapping["images"],
            image_resolution=self.image_resolution,
            image_augmentation=self.image_augmentation,
            rescale_to_minus_one_one=True,
            phase=self.phase,
        )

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

        # Normalization
        norm_field_mapping: Dict[str, str] = {"state": state_key}
        if self.is_train and actions_key is not None:
            norm_field_mapping["actions"] = actions_key

        normalize_transform = self.create_normalize_transform(
            field_mapping=norm_field_mapping,
            normalization_stats=self.normalization_stats,
            normalization_stats_share=self.normalization_stats_share,
            mode=self.normalization_mode,
        )

        # Advantage-aware prompt prefix
        advantage_transform = self.create_advantage_prefix_transform(
            advantage_use=self.advantage_use,
            advantage_threshold=self.advantage_threshold,
            advantage_dropout=self.advantage_dropout,
            phase=self.phase,
        )

        return self.compose_transforms(
            [
                image_transform,
                select_pad_transform,
                action_mode_transform,
                normalize_transform,
                advantage_transform,
            ]
        )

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

        return self.compose_transforms(
            [
                unnormalize_transform,
                restore_transform,
                remove_padding_transform,
            ]
        )

    # ---------- Batch packing ----------
    def generate_mock_observation(self) -> Dict[str, Any]:
          """Generate mock observation that matches the pi0 model's input format"""
          obs = {}
          image_keys = self.key_mapping.get('images', [])
          for img_key in image_keys:
              if img_key in self.image_resolution:
                  H, W = self.image_resolution[img_key]
                  obs[img_key] = np.zeros((3, H, W), dtype=np.float32)

          state_dim = self.action_max_dim
          if self.action_valid_dim:
              state_dim = max(end for _, end in self.action_valid_dim.values())
          obs['state'] = np.zeros(state_dim, dtype=np.float32)
          obs['prompt'] = "This is a fake prompt"
          return obs

    def __call__(self, instances: Sequence[Dict[str, Any]]) -> BatchFeature:
        """Pack a list of raw instances into a BatchFeature for the model."""
        if not instances:
            raise ValueError("Pi0Processor.__call__ received an empty instances list.")

        batch_size = len(instances)
        first = instances[0]

        state_key = self.key_mapping["state"]
        actions_key = self.key_mapping.get("actions")
        prompt_key = self.key_mapping["prompt"]

        # Build reversible mapping for image keys
        images_mapping = dict(self.key_mapping["images"])
        reverse_images_mapping = {v: k for k, v in images_mapping.items()}

        processed: Dict[str, Any] = {}

        # State tensor: (B, D_state)
        processed["state"] = torch.stack([inst[state_key] for inst in instances], dim=0)

        # Actions tensor only in training phase
        if self.is_train and actions_key is not None:
            processed["actions"] = torch.stack([inst[actions_key] for inst in instances], dim=0)

        # Images and image masks
        processed["images"], processed["image_masks"] = [], []

        for key in first.keys():
            # Image fields
            if key in reverse_images_mapping:
                canonical_key = reverse_images_mapping[key]
                image_batch = torch.stack([inst[key] for inst in instances], dim=0)  # (B, C, H, W)
                processed["images"].append(image_batch)
                processed["image_masks"].append(torch.ones(batch_size, dtype=torch.bool))

                # Mark this view as consumed
                images_mapping.pop(canonical_key, None)
                reverse_images_mapping.pop(key, None)

            # Prompt field
            elif key == prompt_key:
                cleaned_texts = [
                    "Task: " + inst[prompt_key].strip().replace("_", " ").replace("\n", " ")
                    for inst in instances
                ]
                if self.advantage_use:
                    advantage_prefixs = [inst["advantage_prefix"] for inst in instances]
                    cleaned_texts = [
                        prefix + task
                        for prefix, task in zip(advantage_prefixs, cleaned_texts)
                    ]

                inputs = self.tokenizer(
                    cleaned_texts,
                    add_special_tokens=True,
                    truncation=True,
                    max_length=self.max_token_length,
                    padding=True if self.is_train else "max_length",
                    return_tensors="pt",
                )
                processed["input_ids"] = inputs["input_ids"]
                processed["attention_mask"] = inputs["attention_mask"].bool()

        # For any image view defined in key_mapping but missing in this batch,
        # create a placeholder tensor with proper spatial size and mask=0.
        for canonical_key in images_mapping.keys():
            target_h, target_w = self.image_resolution.get(
                canonical_key,
                self.image_resolution.get("default", (224, 224)),
            )
            # Start from zeros in [0, 1], then map to [-1, 1]
            placeholder = torch.zeros(
                (batch_size, 3, target_h, target_w),
                dtype=torch.float32,
            )
            placeholder = placeholder * 2 - 1
            processed["images"].append(placeholder)
            processed["image_masks"].append(torch.zeros(batch_size, dtype=torch.bool))

        return BatchFeature(data=processed)

    # ---------- Post-processing ----------
    def post_process(
        self,
        actions: torch.Tensor,
        state: np.ndarray | torch.Tensor,
        dataset_name: str,
    ) -> np.ndarray:
        """Restore model outputs to absolute action space and return numpy array."""

        # Convert state to CPU float tensor
        if isinstance(state, np.ndarray):
            state_tensor = torch.from_numpy(state)
        else:
            state_tensor = state
        state_tensor = state_tensor.float().cpu()

        output = {
            "actions": actions.cpu(),
            "state": state_tensor,
            "dataset_name": dataset_name,
        }

        # Apply: unnormalize → restore delta → remove padding
        output = self.output_transforms(output)

        return output["actions"].cpu().numpy()