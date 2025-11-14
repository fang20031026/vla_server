import torch
import numpy as np
from typing import Sequence, Dict, List, ClassVar, Any, Literal, Optional
from transformers import (
    ProcessorMixin,
    GemmaTokenizer,
    BatchFeature,
)

from vla.trainer.vla_trainer import register_processor
from vla.utils.BaseProcessor import (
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
        state_axis: Literal["base", "torso"] = "base",
        action_axis: Literal["self", "state"] = "self",
        normalization_mode: Literal["mean_std", "quantile", "none"] = "quantile",
        normalization_base_path: str = None,
        normalization_dataset_names: List[str] = ["astribot"],
        share_normalization_stats: bool = False,
        max_len = 200,
        tokenizer: Optional[GemmaTokenizer] = None,
        phase: Literal["train", "eval"] = "train",
        **kwargs):
        self.phase = phase
        if self.phase == "eval":
            self.key_mapping = _DEFAULT_KEY_MAPPING
        else:
            self.key_mapping = key_mapping if key_mapping is not None else _DEFAULT_KEY_MAPPING
        # image processing
        self.image_resolution = image_resolution
        self.image_transform = self._build_image_transformers(image_augmentation)

        # action mode processing
        self.max_action_dim = max_action_dim
        self.valid_action = valid_action
        self.valid_action_dim = sum(max(0, end - start) for start, end in self.valid_action.values())
        self.action_mode = action_mode
        self.delta_action_mask = tuple(delta_action_mask) if delta_action_mask is not None else None
        self._action_transform = self._build_action_transform(
            self.action_mode,
            self.delta_action_mask,
            state_axis=state_axis,
            action_axis=action_axis,
        )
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
            self._shared_stats = next(iter(self.normalization_stats.values())) if share_normalization_stats else None

        # language tokenizer
        self.max_len = max_len
        if tokenizer is None:
            tokenizer = GemmaTokenizer.from_pretrained(
                "google/paligemma-3b-pt-224",
                local_files_only=True,
            )
        super().__init__(tokenizer, **kwargs)
        
    @classmethod
    def register_auto(cls):
        cls.register_for_auto_class("AutoProcessor")

    def compute_state_actions_normalization(self, instances: Sequence[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute the normalization statistics for the state and actions.
        Args:
            instances: A sequence of dictionaries, each containing the state and actions.
        Returns:
            A tuple of numpy arrays, the first is the normalized state, the second is the normalized actions.
        """
        state_key = self.key_mapping["state"]
        actions_key = self.key_mapping["actions"]
        state_batch = np.stack([instance[state_key] for instance in instances], axis=0).astype(np.float32, copy=False)
        actions_batch = np.stack([instance[actions_key] for instance in instances], axis=0).astype(np.float32, copy=False)
        state_batch = self._select_and_pad_valid_dims(
            state_batch,
            self.valid_action,
            max_dim=self.max_action_dim,
        )
        actions_batch = self._select_and_pad_valid_dims(
            actions_batch,
            self.valid_action,
            max_dim=self.max_action_dim,
        )
        state_batch, actions_batch = self._apply_action_mode(
            state_batch,
            actions_batch,
            action_transform=self._action_transform,
        )
        normalized_state_batch = self._normalize_field_batch(
            state_batch,
            "state",
            instances,
            stats_map=self.normalization_stats,
            shared_stats=self._shared_stats,
            mode=self.normalization_mode,
        )
        normalized_actions_batch = self._normalize_field_batch(
            actions_batch,
            "actions",
            instances,
            stats_map=self.normalization_stats,
            shared_stats=self._shared_stats,
            mode=self.normalization_mode,
        )
        return normalized_state_batch, normalized_actions_batch
    
    def __call__(self, instances: Sequence[Dict]) -> BatchFeature:
        processed = {}
        first_instance = instances[0]
        ## repack the data according to the key mapping ###
        state_key = self.key_mapping["state"]
        actions_key = self.key_mapping["actions"]
        images_key = dict(self.key_mapping["images"])
        reverse_images_key = {v: k for k, v in images_key.items()}
        prompt_key = self.key_mapping["prompt"]

        ### transform state and actions into the desired coordinate frame ###
        # select and pad valid dimensions for state and actions
        state_batch = np.stack([instance[state_key] for instance in instances], axis=0).astype(np.float32, copy=False)
        state_batch = self._select_and_pad_valid_dims(
            state_batch,
            self.valid_action,
            max_dim=self.max_action_dim,
        )
        
        if self.phase == "train":
            actions_batch = np.stack([instance[actions_key] for instance in instances], axis=0).astype(np.float32, copy=False)
            actions_batch = self._select_and_pad_valid_dims(
                actions_batch,
                self.valid_action,
                max_dim=self.max_action_dim,
            )

            state_batch, actions_batch = self._apply_action_mode(
                state_batch,
                actions_batch,
                action_transform=self._action_transform,
            )

        elif self.phase == "eval":
            if not self.share_normalization_stats:
                self._last_instances = instances
            self._last_state_batch = state_batch

        ### normalize state and actions ###
        normalized_state_batch = self._normalize_field_batch(
            state_batch,
            "state",
            instances,
            stats_map=self.normalization_stats,
            shared_stats=self._shared_stats,
            mode=self.normalization_mode,
        )
        processed["state"] = torch.from_numpy(normalized_state_batch.astype(np.float32, copy=False))

        if self.phase == "train":
            normalized_actions_batch = self._normalize_field_batch(
                actions_batch,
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
                image_batch = torch.stack([
                        torch.from_numpy(np.array(img, copy=True)) if isinstance(img, np.ndarray) else img
                        for img in (instance[key] for instance in instances)],
                    dim=0,
                )
                target_size = self.image_resolution.get(
                    canonical_key,
                    self.image_resolution.get(
                        "default", (image_batch.shape[-2], image_batch.shape[-1])
                    ),
                )
                resized_image = self.resize_with_pad(image_batch, target_size)
                if self.phase == "train" and canonical_key in self.image_transform:
                    resized_image = self.image_transform[canonical_key](resized_image)
                resized_image = resized_image * 2 - 1  # [0, 1] -> [-1, 1]
                processed["images"].append(resized_image)
                processed["image_masks"].append(torch.ones(len(instances), dtype=torch.bool))
                images_key.pop(canonical_key, None)
                reverse_images_key.pop(key, None)

            ### process prompt ###
            elif key == prompt_key:
                cleaned_text = [instance[prompt_key].strip().replace("_", " ").replace("\n", " ") for instance in instances]
                discretized_states = np.digitize(normalized_state_batch, bins=_STATE_DIGITIZE_BINS) - 1
                state_strings = [
                    " ".join(map(str, discretized_state)) if discretized_state.size > 0 else ""
                    for discretized_state in discretized_states
                ]
                full_prompt = [f"Task: {cleaned_text}, State: {state_string};\nAction: " for cleaned_text, state_string in zip(cleaned_text, state_strings, strict=True)]
                inputs = self.tokenizer(
                    full_prompt,
                    add_special_tokens=True,
                    truncation=True,
                    max_length=self.max_len,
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

        ### convert actions to the desired coordinate frame ###
        if self._action_transform is not None:
            if self._last_state_batch is None:
                raise ValueError("Cannot restore actions to base coordinate frame: missing state information. Please provide `state` field when calling the processor in inference mode.")
            actions_np = self._action_transform.restore(
                self._last_state_batch,
                actions_np,
            )

        ### remove padding dimensions ###
        if self.valid_action_dim < actions_np.shape[-1]:
            actions_np = actions_np[..., : self.valid_action_dim]

        return actions_np
