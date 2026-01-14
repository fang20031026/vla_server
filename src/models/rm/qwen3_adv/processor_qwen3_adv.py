import copy
import json
import logging
import os
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoProcessor, BatchFeature, ProcessorMixin, Qwen3VLProcessor

from src.trainer.trainer import register_processor
from src.utils.BaseProcessor import BaseProcessor
from src.utils.normalize import save

_STATE_DIGITIZE_BINS = np.linspace(-1.0, 1.0, 257, dtype=np.float32)[:-1]


@register_processor("qwen3adv")
class Qwen3AdvProcessor(ProcessorMixin, BaseProcessor):
    """Processor for Qwen3 Advantage Model."""

    attributes: ClassVar[List[str]] = ["vl_processor"]
    vl_processor_class: str = "ProcessorMixin"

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
        state_use: bool = False,
        normalization_mode: Literal["mean_std", "quantile"] = "quantile",
        normalization_per_timestep: bool = False,
        normalization_base_path: Optional[str] = None,
        normalization_stats_share: bool = True,
        default_prompts: Optional[Dict[str, str]] = None,
        max_token_length: int = 200,
        vl_processor: Optional[ProcessorMixin] = None,
        phase: Literal["train", "eval"] = "train",
        **kwargs,
    ):
        # Phase flag
        self.phase = phase
        self.key_mapping: Dict[str, Any] = copy.deepcopy(key_mapping)

        # Image configuration
        self.image_resolution: Dict[str, Tuple[int, int]] = copy.deepcopy(image_resolution)
        self.image_augmentation: Dict[str, Dict[str, Any]] = copy.deepcopy(image_augmentation)
        self.image_num = len(self.key_mapping["images"])
        self.image_input_keys = list(self.key_mapping.get("images", {}).values())

        # Action configuration
        self.action_valid_dim: Dict[str, Tuple[int, int]] = copy.deepcopy(action_valid_dim)
        self.action_max_dim = action_max_dim
        self.action_mode = action_mode
        self.action_delta_mask = tuple(action_delta_mask) if action_delta_mask is not None else None
        self.state_axis = state_axis
        self.action_axis = action_axis
        self.state_use = state_use

        # Normalization configuration
        self.normalization_mode = normalization_mode
        self.normalization_per_timestep = normalization_per_timestep
        self.normalization_base_path = normalization_base_path
        self.normalization_stats_share = normalization_stats_share
        self.normalization_stats = self._load_normalization_stats(
            self.normalization_mode,
            self.normalization_base_path,
        )

        # Default prompts configuration
        self.default_prompts = default_prompts

        # Preload episode_length max values for efficient lookup
        self._episode_length_max_cache = {
            dataset_name: stats["episode_length"].max[0]
            for dataset_name, stats in self.normalization_stats.items()
            if dataset_name != "share_norm" and "episode_length" in stats
        }

        # Prepare vision-language processor
        self.max_token_length = max_token_length
        if vl_processor is None:
            vl_processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-2B-Instruct")

        # Build transform pipelines
        self.input_transforms = self.build_input_transforms()
        self.eval_transforms = self.build_eval_transforms()
        self.output_transforms = self.build_output_transforms()

        # Initialize ProcessorMixin / BaseProcessor
        super().__init__(vl_processor)

    # ---------- Convenience properties ----------
    @property
    def is_train(self) -> bool:
        """Return True if processor is in training phase."""
        return self.phase == "train"

    @property
    def tokenizer(self):
        """Return the tokenizer from vl_processor for HuggingFace Trainer compatibility."""
        return self.vl_processor.tokenizer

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
            "state_use": self.state_use,
            "normalization_mode": self.normalization_mode,
            "normalization_per_timestep": self.normalization_per_timestep,
            "normalization_base_path": self.normalization_base_path,
            "normalization_stats_share": self.normalization_stats_share,
            "default_prompts": self.default_prompts,
            "max_token_length": self.max_token_length,
        }

    @classmethod
    def register_auto(cls) -> None:
        """Register this processor for AutoProcessor."""
        cls.register_for_auto_class("AutoProcessor")

    # ---------- Saving / loading ----------
    def save_pretrained(self, save_directory: str, **kwargs: Any) -> None:
        """Save processor, tokenizer, and normalization assets."""
        save_directory = os.path.join(save_directory, "processor")
        os.makedirs(save_directory, exist_ok=True)

        # Save vl_processor (Qwen3VLProcessor)
        if getattr(self, "vl_processor", None) is not None:
            self.vl_processor.save_pretrained(save_directory)

        # Prepare processor config
        config: Dict[str, Any] = copy.deepcopy(self.init_config)
        config["processor_class"] = self.__class__.__name__
        config["vl_processor_class"] = (
            self.vl_processor.__class__.__name__ if getattr(self, "vl_processor", None) is not None else None
        )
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
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs: Any) -> "Qwen3AdvProcessor":
        """Load processor and vl_processor from a directory."""
        # Load processor config
        processor_directory = os.path.join(pretrained_model_name_or_path, "processor")
        config_path = os.path.join(processor_directory, "processor_config.json")
        if not os.path.isfile(config_path):
            raise FileNotFoundError(
                f"Qwen3AdvProcessor config file not found at {config_path}. "
                "Make sure `save_pretrained` was called for this processor."
            )

        with open(config_path, "r", encoding="utf-8") as f:
            init_config: Dict[str, Any] = json.load(f)

        # Remove meta fields
        init_config.pop("processor_class", None)
        init_config.pop("vl_processor_class", None)

        # Type restoration for tuples and sequences
        if "image_resolution" in init_config and isinstance(init_config["image_resolution"], dict):
            init_config["image_resolution"] = {k: tuple(v) for k, v in init_config["image_resolution"].items()}

        if "action_valid_dim" in init_config and isinstance(init_config["action_valid_dim"], dict):
            init_config["action_valid_dim"] = {k: tuple(v) for k, v in init_config["action_valid_dim"].items()}

        if "action_delta_mask" in init_config and init_config["action_delta_mask"] is not None:
            init_config["action_delta_mask"] = tuple(init_config["action_delta_mask"])

        # Load vl_processor unless explicitly provided
        vl_processor = kwargs.pop("vl_processor", None)
        if vl_processor is None:
            vl_processor = Qwen3VLProcessor.from_pretrained(processor_directory)

        # Force normalization_base_path to the internal saved location
        norms_root = Path(processor_directory) / "norm_stats"
        if norms_root.exists():
            init_config["normalization_base_path"] = str(norms_root)

        # Allow caller to override any init_config field via kwargs
        allowed_override_keys = {
            "phase",
            "key_mapping",
            "normalization_base_path",
            "max_token_length",
        }
        user_overrides = {k: v for k, v in kwargs.items() if k in allowed_override_keys}
        init_config.update(user_overrides)

        return cls(vl_processor=vl_processor, **init_config)

    # ---------- Transform pipelines ----------
    def build_input_transforms(self) -> Callable:
        """Build the complete per-sample transform pipeline for image pairs."""

        # Image transform - handles multi-frame (2, H, W, C) automatically
        image_transform = self.create_image_transform(
            images_mapping=self.key_mapping["images"],
            image_resolution=self.image_resolution,
            image_augmentation=self.image_augmentation,
            phase=self.phase,
            rescale_to_minus_one_one=False,
        )
        transforms = [image_transform]

        if self.state_use:
            state_key = self.key_mapping["state"]
            # Select and pad state fields (for state pairs)
            select_pad_transform = self.create_select_pad_pair_transform(
                field_keys=[state_key],
                action_valid_dim=self.action_valid_dim,
                action_max_dim=self.action_max_dim,
            )

            # Apply action-mode transform for state pairs
            action_mode_transform = self.create_action_pair_transform(
                mode="apply",
                state_key=state_key,
                actions_key=None,
                action_mode=self.action_mode,
                action_delta_mask=self.action_delta_mask,
                state_axis=self.state_axis,
                action_axis=self.action_axis,
                action_valid_dim=self.action_valid_dim,
            )

            # Normalization for state pairs
            normalize_transform = self.create_normalize_pair_transform(
                field_mapping={"state": state_key},
                normalization_stats=self.normalization_stats,
                normalization_stats_share=self.normalization_stats_share,
                mode=self.normalization_mode,
            )

            transforms.extend(
                [
                    select_pad_transform,
                    action_mode_transform,
                    normalize_transform,
                ]
            )

        # Add default prompt transform if configured
        if self.default_prompts is not None:
            default_prompt_transform = self.create_default_prompt_transform(
                default_prompts=self.default_prompts,
                prompt_key=self.key_mapping.get("prompt", "prompt"),
            )
            transforms.append(default_prompt_transform)

        return self.compose_transforms(transforms)

    def build_eval_transforms(self) -> Callable:
        """Build eval-time per-sample transforms (no random image augmentation)."""
        # Image transform - handles multi-frame (2, H, W, C) automatically
        image_transform = self.create_image_transform(
            images_mapping=self.key_mapping["images"],
            image_resolution=self.image_resolution,
            image_augmentation=self.image_augmentation,
            phase="eval",
            rescale_to_minus_one_one=False,
        )
        transforms = [image_transform]

        if self.state_use:
            state_key = self.key_mapping["state"]
            select_pad_transform = self.create_select_pad_pair_transform(
                field_keys=[state_key],
                action_valid_dim=self.action_valid_dim,
                action_max_dim=self.action_max_dim,
            )

            action_mode_transform = self.create_action_pair_transform(
                mode="apply",
                state_key=state_key,
                actions_key=None,
                action_mode=self.action_mode,
                action_delta_mask=self.action_delta_mask,
                state_axis=self.state_axis,
                action_axis=self.action_axis,
                action_valid_dim=self.action_valid_dim,
            )

            normalize_transform = self.create_normalize_pair_transform(
                field_mapping={"state": state_key},
                normalization_stats=self.normalization_stats,
                normalization_stats_share=self.normalization_stats_share,
                mode=self.normalization_mode,
            )

            transforms.extend(
                [
                    select_pad_transform,
                    action_mode_transform,
                    normalize_transform,
                ]
            )

        # Add default prompt transform if configured
        if self.default_prompts is not None:
            default_prompt_transform = self.create_default_prompt_transform(
                default_prompts=self.default_prompts,
                prompt_key=self.key_mapping.get("prompt", "prompt"),
            )
            transforms.append(default_prompt_transform)

        return self.compose_transforms(transforms)

    # ---------- State pair transform methods ----------
    def create_select_pad_pair_transform(
        self,
        field_keys: List[str],
        action_valid_dim: Dict[str, Tuple[int, int]],
        action_max_dim: int,
    ) -> Callable:
        """Create transform for state pairs."""
        single_transform = self.create_select_pad_transform(
            field_keys=field_keys,
            action_valid_dim=action_valid_dim,
            action_max_dim=action_max_dim,
        )

        def select_pad_pair_transform(instance: Dict) -> Dict:
            for key in field_keys:
                if key not in instance:
                    continue
                # instance[key] has shape (2, D)
                state_pair = instance[key]
                state1 = state_pair[0]  # (D,)
                state2 = state_pair[1]  # (D,)

                # Process each state
                temp1 = {key: state1}
                temp2 = {key: state2}
                temp1 = single_transform(temp1)
                temp2 = single_transform(temp2)

                # Store as separate keys
                instance[f"{key}_state1"] = temp1[key]
                instance[f"{key}_state2"] = temp2[key]
                del instance[key]

            return instance

        return select_pad_pair_transform

    def create_action_pair_transform(
        self,
        mode: str,
        state_key: str,
        actions_key: Optional[str],
        action_mode: str,
        action_delta_mask: Optional[Tuple[int, ...]],
        state_axis: str,
        action_axis: str,
        action_valid_dim: Dict[str, Tuple[int, int]],
    ) -> Callable:
        """Create action transform for state pairs."""
        single_transform = self.create_action_transform(
            mode=mode,
            state_key=state_key,
            actions_key=actions_key,
            action_mode=action_mode,
            action_delta_mask=action_delta_mask,
            state_axis=state_axis,
            action_axis=action_axis,
            action_valid_dim=action_valid_dim,
        )

        def action_pair_transform(instance: Dict) -> Dict:
            # Process state1
            state1_key = f"{state_key}_state1"
            if state1_key in instance:
                temp1 = {state_key: instance[state1_key]}
                temp1 = single_transform(temp1)
                instance[state1_key] = temp1[state_key]

            # Process state2
            state2_key = f"{state_key}_state2"
            if state2_key in instance:
                temp2 = {state_key: instance[state2_key]}
                temp2 = single_transform(temp2)
                instance[state2_key] = temp2[state_key]

            return instance

        return action_pair_transform

    def create_normalize_pair_transform(
        self,
        field_mapping: Dict[str, str],
        normalization_stats: Dict,
        normalization_stats_share: bool,
        mode: str,
    ) -> Callable:
        """Create normalization transform for state pairs."""
        single_transform = self.create_normalize_transform(
            field_mapping=field_mapping,
            normalization_stats=normalization_stats,
            normalization_stats_share=normalization_stats_share,
            mode=mode,
        )

        def normalize_pair_transform(instance: Dict) -> Dict:
            for _, key in field_mapping.items():
                state1_key = f"{key}_state1"
                state2_key = f"{key}_state2"

                if state1_key in instance:
                    temp1 = {key: instance[state1_key], "dataset_name": instance.get("dataset_name")}
                    temp1 = single_transform(temp1)
                    instance[state1_key] = temp1[key]

                if state2_key in instance:
                    temp2 = {key: instance[state2_key], "dataset_name": instance.get("dataset_name")}
                    temp2 = single_transform(temp2)
                    instance[state2_key] = temp2[key]

            return instance

        return normalize_pair_transform

    # ---------- Batch packing ----------
    def __call__(self, instances: Sequence[Dict]) -> BatchFeature:
        """Pack a list of raw instances into a BatchFeature for the model."""
        if not instances:
            raise ValueError("Qwen3AdvProcessor.__call__ received an empty instances list.")

        state_key = self.key_mapping["state"]
        prompt_key = self.key_mapping["prompt"]

        processed: Dict[str, Any] = {}

        # Images for state1 and state2 - flatten into single list per sample
        # Each sample has: [state1_cam1, state1_cam2, ..., state2_cam1, state2_cam2, ...]
        # Image pairs after transform have shape (2, C, H, W)
        images_nested = []
        for instance in instances:
            sample_images = []
            # Add all state1 images (first frame of each pair)
            for key in self.image_input_keys:
                image_pair = instance[key]  # (2, C, H, W)
                sample_images.append(image_pair[0])  # state1 image
            # Add all state2 images (second frame of each pair)
            for key in self.image_input_keys:
                image_pair = instance[key]  # (2, C, H, W)
                sample_images.append(image_pair[1])  # state2 image
            images_nested.append(sample_images)

        # Prompt - Qwen3-VL uses <|image_pad|> as image token
        image_token = self.vl_processor.image_token
        # Create tokens for both states
        state1_image_tokens = " ".join([image_token] * self.image_num)
        state2_image_tokens = " ".join([image_token] * self.image_num)
        cleaned_text = [instance[prompt_key].strip().replace("_", " ").replace("\n", " ") for instance in instances]

        if self.state_use:
            state1_key = f"{state_key}_state1"
            state2_key = f"{state_key}_state2"

            state1_batch = torch.stack([instance[state1_key] for instance in instances], dim=0)
            state2_batch = torch.stack([instance[state2_key] for instance in instances], dim=0)

            # Discretize states into bins
            discretized_states1 = np.digitize(state1_batch.numpy(), bins=_STATE_DIGITIZE_BINS) - 1
            discretized_states2 = np.digitize(state2_batch.numpy(), bins=_STATE_DIGITIZE_BINS) - 1

            state1_strings = [
                " ".join(map(str, ds)) if ds.size > 0 else ""
                for ds in discretized_states1
            ]
            state2_strings = [
                " ".join(map(str, ds)) if ds.size > 0 else ""
                for ds in discretized_states2
            ]

            # Create prompt with both states
            full_prompt = [
                f"{state1_image_tokens} {state2_image_tokens}\nTask: {text}\nState1: {s1}; State2: {s2};\nAdvantage:"
                for text, s1, s2 in zip(cleaned_text, state1_strings, state2_strings, strict=True)
            ]
        else:
            # Create prompt without state
            full_prompt = [
                f"{state1_image_tokens} {state2_image_tokens}\nTask: {text};\nAdvantage:"
                for text in cleaned_text
            ]

        # In eval phase, we don't need ground truth advantage
        if self.phase == "train":
            # Get values for both states and compute advantage
            values1 = np.stack(
                [instance["value1"].numpy() for instance in instances], axis=0
            )
            values2 = np.stack(
                [instance["value2"].numpy() for instance in instances], axis=0
            )

            # Compute advantage = value2 - value1
            advantages = values2 - values1

            # Store as labels (float tensor for regression)
            processed["labels"] = torch.tensor(advantages, dtype=torch.float32)

        inputs = self.vl_processor(
            images=images_nested,
            text=full_prompt,
            padding=True,
            truncation=True,
            max_length=self.max_token_length,
            return_tensors="pt",
        )

        processed.update(**inputs)
        return BatchFeature(data=processed)
