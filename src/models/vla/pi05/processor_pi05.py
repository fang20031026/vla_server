import torch
import numpy as np
from typing import Sequence, Dict, List, ClassVar, Any, Literal, Optional, Callable
from transformers import (
    ProcessorMixin,
    GemmaTokenizer,
    BatchFeature,
)

from src.trainer.vla_trainer import register_processor
from src.utils.BaseProcessor import (
    BaseProcessor,
    _DEFAULT_IMAGE_AUGMENTATION,
    _DEFAULT_KEY_MAPPING,
    _DEFAULT_VALID_ACTION,
)

_STATE_DIGITIZE_BINS = np.linspace(-1.0, 1.0, 257, dtype=np.float32)[:-1]

@register_processor("pi05")
class Pi05Processor(ProcessorMixin, BaseProcessor):
    attributes: ClassVar[List[str]] = ["tokenizer"]
    tokenizer_class: str = "GemmaTokenizer"
    def __init__(
        self,
        key_mapping: Optional[dict] = None,
        image_resolution: dict[str, (int, int)] = {"head": (224, 224), "left wrist": (224, 224), "right wrist": (224, 224)},
        image_augmentation: dict[str, dict[str, Any]] = _DEFAULT_IMAGE_AUGMENTATION,
        max_action_dim: int = 32,
        valid_action: dict[str, (int, int)] = _DEFAULT_VALID_ACTION,
        action_mode: Literal["delta_so3", "delta_joints", "absolute"] = "delta_so3",
        delta_action_mask: Sequence[int] | None = None,
        state_axis: Literal["base", "torso", "abstorso"] = "base",
        action_axis: Literal["self", "base", "torso"] = "self",
        normalization_mode: Literal["mean_std", "quantile", "none"] = "quantile",
        normalization_base_path: str = None,
        normalization_dataset_names: List[str] = ["astribot"],
        share_normalization_stats: bool = True,
        use_advantage: bool = False,
        advantage_threshold: float = 0.0,
        advantage_dropout: float = 0.3,
        max_token_length: int = 200,
        tokenizer: Optional[GemmaTokenizer] = None,
        phase: Literal["train", "eval"] = "train",
        **kwargs):
        self.phase = phase
        self.key_mapping = key_mapping if key_mapping is not None else _DEFAULT_KEY_MAPPING

        # image processing
        self.image_resolution = image_resolution
        self.image_augmentation = image_augmentation

        # actiion processing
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
        else:
            self.normalization_stats = self._load_normalization_stats(
                normalization_base_path,
                normalization_dataset_names,
                share_normalization_stats,
            )
            self._shared_stats = self.normalization_stats.get("share_norm") if share_normalization_stats else None

        # advantage filtering
        self.use_advantage = use_advantage
        self.advantage_threshold = advantage_threshold
        self.advantage_dropout = advantage_dropout

        # build transforms
        self.input_transforms = self.build_input_transforms()
        self.output_transforms = self.build_output_transforms()

        # language tokenizer
        self.max_token_length = max_token_length
        if tokenizer is None:
            tokenizer = GemmaTokenizer.from_pretrained(
                "google/paligemma-3b-pt-224",
                local_files_only=True,
            )
        super().__init__(tokenizer, **kwargs)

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

        # Create advantage prompt transform
        advantage_transform = self.create_advantage_prompt_transform(
            prompt_key=self.key_mapping["prompt"],
            use_advantage=self.use_advantage,
            advantage_threshold=self.advantage_threshold,
            advantage_dropout=self.advantage_dropout,
            phase=self.phase,
        )

        # Compose all transforms
        transforms = [
            image_transform,
            select_pad_transform,
            action_mode_transform,
            normalize_transform,
            advantage_transform,  # Add advantage prefix to prompt
        ]
        return self.compose_transforms(transforms)

    def build_output_transforms(self) -> Callable:
        # Create unnormalize transform
        unnormalize_transform = self.create_unnormalize_transform(
            field_mapping={
                "actions": "actions",
            },
            normalization_stats=self.normalization_stats,
            shared_stats=self._shared_stats,
            mode=self.normalization_mode,
        )

        # Create restore transform (inverse of action mode transform)
        restore_transform = self.create_action_transform(
            mode="restore",
            state_key=self.key_mapping["state"],
            actions_key=self.key_mapping["actions"],
            action_mode=self.action_mode,
            delta_action_mask=self.delta_action_mask,
            state_axis=self.state_axis,
            action_axis=self.action_axis,
            valid_action=self.valid_action,
        )

        # Create transform to remove padding dimensions
        remove_padding_transform = self.create_remove_padding_transform(
            field_keys=["actions"],
            valid_action=self.valid_action,
        )

        # Compose transforms
        transforms = [
            restore_transform,
            unnormalize_transform,
            remove_padding_transform,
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
        prompt_key = self.key_mapping["prompt"]

        ### state and action ###
        processed["state"] = torch.stack([instance[state_key] for instance in instances], dim=0)
        if self.phase == "train":
            processed["actions"] = torch.stack([instance[actions_key] for instance in instances], dim=0)

        processed["images"], processed["image_masks"] = [], []
        for key in first_instance.keys():
            ### process images ###
            if key in reverse_images_key:
                canonical_key = reverse_images_key[key]
                image_batch = torch.stack([instance[key] for instance in instances], dim=0)
                processed["images"].append(image_batch)
                processed["image_masks"].append(torch.ones(len(instances), dtype=torch.bool))
                images_key.pop(canonical_key, None)
                reverse_images_key.pop(key, None)

            ### process prompt ###
            elif key == prompt_key:
                # Clean prompt texts (advantage prefix already added by transform pipeline)
                cleaned_texts = [
                    inst[prompt_key].strip().replace("_", " ").replace("\n", " ")
                    for inst in instances
                ]
                # Generate state strings
                discretized_states = np.digitize(normalized_state_batch, bins=_STATE_DIGITIZE_BINS) - 1
                state_strings = [
                    " ".join(map(str, ds)) if ds.size > 0 else ""
                    for ds in discretized_states
                ]
                # Combine into full prompts
                full_prompt = [
                    f"Task: {text}, State: {state};\nAction: "
                    for text, state in zip(cleaned_texts, state_strings, strict=True)
                ]
                # Tokenize
                inputs = self.tokenizer(
                    full_prompt,
                    add_special_tokens=True,
                    truncation=True,
                    max_length=self.max_token_length,
                    padding=True if self.phase == "train" else "max_length",
                    return_tensors="pt",
                )
                processed["input_ids"], processed["attention_mask"] = inputs["input_ids"], inputs["attention_mask"].bool()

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
