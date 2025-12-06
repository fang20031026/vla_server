import torch
import numpy as np
from typing import Sequence, Dict, List, ClassVar, Any, Literal, Optional, Callable

from transformers import (
    ProcessorMixin,
    BatchFeature,
    AutoTokenizer,
    Gemma3ImageProcessor,
    Gemma3Processor,
)

from src.trainer.vla_trainer import register_processor
from src.utils.BaseProcessor import (
    BaseProcessor,
    _DEFAULT_IMAGE_AUGMENTATION,
    _DEFAULT_KEY_MAPPING,
    _DEFAULT_VALID_ACTION,
)

_STATE_DIGITIZE_BINS = np.linspace(-1.0, 1.0, 257, dtype=np.float32)[:-1]
_VALUE_DIGITIZE_BINS = np.linspace(-1.0, 0.0, 201, dtype=np.float32)

@register_processor("pi06value")
class Pi06ValueProcessor(ProcessorMixin, BaseProcessor):
    attributes: ClassVar[List[str]] = ["vl_processor"]
    vl_processor_class: str = "ProcessorMixin"
    def __init__(
        self,
        key_mapping: Optional[dict] = None,
        image_resolution: dict[str, (int, int)] = {"head": (224, 224), "left wrist": (224, 224), "right wrist": (224, 224)},
        image_augmentation: dict[str, dict[str, Any]] = _DEFAULT_IMAGE_AUGMENTATION,
        max_action_dim: int = 32,
        valid_action: dict[str, (int, int)] = _DEFAULT_VALID_ACTION,
        action_mode: Literal["delta_so3", "delta_joints", "absolute"] = "delta_so3",
        delta_action_mask: Sequence[int] | None = None,
        using_state: bool = True,
        state_axis: Literal["base", "torso"] = "base",
        action_axis: Literal["self", "state"] = "self",
        normalization_mode: Literal["mean_std", "quantile", "none"] = "quantile",
        normalization_base_path: str = None,
        normalization_dataset_names: List[str] = ["astribot"],
        share_normalization_stats: bool = False,
        max_token_length: int = 200,
        phase: Literal["train", "eval"] = "train",
        **kwargs):
        self.phase = phase
        self.key_mapping = key_mapping if key_mapping is not None else _DEFAULT_KEY_MAPPING

        # image processing
        self.image_resolution = image_resolution
        self.image_augmentation = image_augmentation
        self.num_cameras = len(self.key_mapping['images'])

        # action mode processing
        self.using_state = using_state
        self.max_action_dim = max_action_dim
        self.valid_action = valid_action
        self.action_mode = action_mode
        self.delta_action_mask = tuple(delta_action_mask) if delta_action_mask is not None else None
        self.state_axis = state_axis
        self.action_axis = action_axis

        # normalization processing
        self.normalization_mode = normalization_mode
        self.normalization_dataset_names = normalization_dataset_names
        self.share_normalization_stats = share_normalization_stats
        if normalization_mode == "none":
            self.normalization_stats = None
            self._shared_stats = None
            self._episode_length_max_cache = None
        else:
            self.normalization_stats = self._load_normalization_stats(
                normalization_base_path,
                normalization_dataset_names,
                share_normalization_stats,
            )
            self._shared_stats = self.normalization_stats.get("share_norm") if share_normalization_stats else None

            # Preload episode_length max values for efficient lookup
            self._episode_length_max_cache = {
                dataset_name: stats["episode_length"].max[0]
                for dataset_name, stats in self.normalization_stats.items()
                if dataset_name != "share_norm" and "episode_length" in stats
            }

        # build transforms
        self.input_transforms = self.build_input_transforms()
        self.output_transforms = self.build_output_transforms()

        # Prepare vision-language processor
        self.max_token_length = max_token_length
        tokenizer = AutoTokenizer.from_pretrained(
            "google/gemma-3-270m",
        )
        tokenizer.add_eos_token = False
        vl_processor = Gemma3Processor(
            image_processor=Gemma3ImageProcessor(do_normalize=False, do_convert_rgb=True),
            tokenizer=tokenizer,
        )
        super().__init__(vl_processor, **kwargs)

    def build_input_transforms(self) -> Callable:
        """Build the complete per-sample transform pipeline."""
        # Create image transform
        image_transform = self.create_image_transform(
            images_mapping=self.key_mapping["images"],
            image_resolution=self.image_resolution,
            image_augmentation=self.image_augmentation,
            phase=self.phase,
            rescale_to_minus_one_one=False,
        )
        transforms = [image_transform]

        if self.using_state:
            # Create state and action selection and padding transform
            select_pad_transform = self.create_select_pad_transform(
                field_keys=[self.key_mapping["state"], self.key_mapping["actions"]],
                valid_action=self.valid_action,
                max_action_dim=self.max_action_dim,
            )

            # Create action mode transform (delta/absolute/frame conversion)
            action_mode_transform = self.create_action_transform(
                mode="apply",
                state_key=self.key_mapping["state"],
                actions_key=self.key_mapping["actions"],
                action_mode=self.action_mode,
                delta_action_mask=self.delta_action_mask,
                state_axis=self.state_axis,
                action_axis=self.action_axis,
                valid_action=self.valid_action,
            )

            # Create normalization transform
            normalize_transform = self.create_normalize_transform(
                field_mapping={
                    "state": self.key_mapping["state"],
                    "actions": self.key_mapping["actions"],
                },
                normalization_stats=self.normalization_stats,
                shared_stats=self._shared_stats,
                mode=self.normalization_mode,
            )
            transforms.extend([
                select_pad_transform,
                action_mode_transform,
                normalize_transform,
            ])

        # Compose all transforms
        return self.compose_transforms(transforms)

    @classmethod
    def register_auto(cls):
        cls.register_for_auto_class("AutoProcessor")

    def __call__(self, instances: Sequence[Dict]) -> BatchFeature:
        processed = {}
        first_instance = instances[0]
        ### repack the data according to the key mapping ###
        state_key = self.key_mapping["state"]
        images_key = dict(self.key_mapping["images"])
        reverse_images_key = {v: k for k, v in images_key.items()}
        prompt_key = self.key_mapping["prompt"]

        if self.using_state:
            state_batch = torch.stack([instance[state_key] for instance in instances], dim=0)

        images_input = []
        for key in first_instance.keys():
            ### process images ###
            if key in reverse_images_key:
                image_batch = torch.stack([instance[key] for instance in instances], dim=0)
                images_input.append(image_batch)

            ### process prompt ###
            elif key == prompt_key:
                # image token
                image_tokens = " ".join([self.vl_processor.boi_token] * self.num_cameras)

                cleaned_text = [instance[prompt_key].strip().replace("_", " ").replace("\n", " ") for instance in instances]

                if self.using_state:
                    # Discretize state into bins
                    discretized_states = np.digitize(state_batch, bins=_STATE_DIGITIZE_BINS) - 1
                    state_strings = [
                        " ".join(map(str, discretized_state)) if discretized_state.size > 0 else ""
                        for discretized_state in discretized_states
                    ]

                    # Create prompt with state
                    full_prompt = [
                        f"{image_tokens}\nTask: {text}, State: {state_string};\nValue:"
                        for text, state_string in zip(cleaned_text, state_strings, strict=True)
                    ]
                else:
                    # Create prompt without state
                    full_prompt = [
                        f"{image_tokens}\nTask: {text};\nValue:"
                        for text in cleaned_text
                    ]

                processed["full_prompt"] = full_prompt

        # In eval phase, we don't need ground truth value
        if self.phase == "train":
            values = np.stack([reward.numpy() for reward in (instance['reward'] for instance in instances)], axis=0)
            is_episode_successes = np.stack([is_episode_success.numpy() for is_episode_success in (instance['is_episode_success'] for instance in instances)], axis=0)
            # Get max_episode_length for each sample from preloaded cache
            max_episode_lengths = np.array([
                self._episode_length_max_cache[instance["dataset_name"]]
                for instance in instances
            ], dtype=np.float32)
            # Add episode end reward
            values = values + (1 - is_episode_successes) * max_episode_lengths

            # Normalize values using max_episode_length
            normalized_values = values / max_episode_lengths
            discretized_values = np.digitize(normalized_values, bins=_VALUE_DIGITIZE_BINS)

            # Store as labels directly (classification targets: 0-200)
            processed["labels"] = torch.tensor(discretized_values, dtype=torch.long)

        # transform images into List[List[cam_1, cam_2, ...]]
        batch_size = images_input[0].shape[0]
        images_nested: List[List[torch.Tensor]] = [[] for _ in range(batch_size)]
        for cam_images in images_input:
            for batch_idx in range(batch_size):
                images_nested[batch_idx].append(cam_images[batch_idx])

        inputs = self.vl_processor(
            images=images_nested,
            text=processed.pop("full_prompt"),
            do_rescale=False,
            padding=True, #"max_length"
            truncation=True,
            max_length=self.max_token_length,
            return_tensors="pt",
        )

        processed.update(**inputs)
        return BatchFeature(data=processed)