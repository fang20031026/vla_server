import torch
import numpy as np
from typing import Sequence, Dict, List, ClassVar, Any, Literal
from transformers import ProcessorMixin, GemmaTokenizer, BatchFeature

from ..utils.BaseProcessor import BaseProcessor
from vla.trainer.processor_factory import register_processor

_DEFAULT_IMAGE_AUGMENTATION: dict[str, dict[str, Any]] = {
    "head": {
        "random_resized_crop": {
            "scale": (0.95, 0.95),
            "ratio": (1.0, 1.0),
        },
        "rotation": {
            "degrees": (-5.0, 5.0),
            "fill": 0.0,
        },
        "color_jitter": {
            "brightness": (0.7, 1.3),
            "contrast": (0.6, 1.4),
            "saturation": (0.5, 1.5),
        },
    },
    "left wrist": {
        "color_jitter": {
            "brightness": (0.7, 1.3),
            "contrast": (0.6, 1.4),
            "saturation": (0.5, 1.5),
        },
    },
    "right wrist": {
        "color_jitter": {
            "brightness": (0.7, 1.3),
            "contrast": (0.6, 1.4),
            "saturation": (0.5, 1.5),
        },
    },
}

_STATE_DIGITIZE_BINS = np.linspace(-1.0, 1.0, 257, dtype=np.float32)[:-1]

@register_processor("pi05")
class Pi05Processor(ProcessorMixin, BaseProcessor):
    attributes: ClassVar[List[str]] = ["tokenizer"]
    tokenizer_class: str = "GemmaTokenizer"
    def __init__(
        self,
        image_resolution: dict[str, (int, int)] = {"head": (224, 224), "left wrist": (224, 224), "right wrist": (224, 224)},
        image_augmentation: dict[str, dict[str, Any]] = _DEFAULT_IMAGE_AUGMENTATION,
        action_mode: Literal["delta_so3", "delta_joints", "absolute"] = "delta_so3",
        delta_action_mask: Sequence[int] | None = None,
        state_axis: Literal["base", "torso"] = "base",
        action_axis: Literal["self", "state"] = "self",
        normalization_mode: Literal["mean_std", "quantile", "none"] = "mean_std",
        normalization_base_path: str = None,
        normalization_dataset_names: List[str] = ["astribot"],
        share_normalization_stats: bool = False,
        max_len = 200,
        tokenizer=None,
        **kwargs):
        # image processing
        self.image_resolution = image_resolution
        self.image_transform = self._build_image_transformers(image_augmentation)

        # action mode processing
        self.action_mode = action_mode
        self.delta_action_mask = tuple(delta_action_mask) if delta_action_mask is not None else None
        self._action_transform = self._build_action_transform(
            self.action_mode,
            self.delta_action_mask,
            state_axis=state_axis,
            action_axis=action_axis,
        )
        self._last_instances: Sequence[Dict] | None = None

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
        
    def __call__(self, instances: Sequence[Dict]) -> BatchFeature:
        processed = {}
        first_instance = instances[0]
        train = False

        ### transform state and actions into the desired coordinate frame ###
        state_batch_raw = None
        if "state" in first_instance:
            state_batch_raw = np.stack([instance["state"] for instance in instances], axis=0).astype(np.float32, copy=False)
        actions_batch_raw = None
        if "actions" in first_instance:
            train = True
            actions_batch_raw = np.stack([instance["actions"] for instance in instances], axis=0).astype(np.float32, copy=False)

            state_batch_raw, actions_batch_raw = self._apply_action_mode(
                state_batch_raw,
                actions_batch_raw,
                action_transform=self._action_transform,
            )
        if not train and not self.share_normalization_stats:
            self._last_instances = instances

        ### normalize state and actions ###
        normalized_state_batch = None
        if state_batch_raw is not None:
            normalized_state_batch = self._normalize_field_batch(
                state_batch_raw,
                "state",
                instances,
                stats_map=self.normalization_stats,
                shared_stats=self._shared_stats,
                mode=self.normalization_mode,
            )
        normalized_actions_batch = None
        if actions_batch_raw is not None:
            normalized_actions_batch = self._normalize_field_batch(
                actions_batch_raw,
                "actions",
                instances,
                stats_map=self.normalization_stats,
                shared_stats=self._shared_stats,
                mode=self.normalization_mode,
            )

        for key in first_instance.keys():
            ### process images ###
            if key == "images":
                processed["images"], processed["image_masks"] = [], []
                for cam_key in instances[0]["images"].keys():
                    processed.setdefault("images", {})
                    image_batch = torch.stack([instance["images"][cam_key] for instance in instances], axis=0)

                    target_size = self.image_resolution.get(
                        cam_key,
                        self.image_resolution.get(
                            "default", (image_batch.shape[-2], image_batch.shape[-1])
                        ),
                    )
                    resized_image = self.resize_with_pad(image_batch, target_size)
                    if train and cam_key in self.image_transform:
                        resized_image = self.image_transform[cam_key](resized_image)
                    resized_image = resized_image * 2 - 1  # [0, 1] -> [-1, 1]
                    processed["images"].append(resized_image)
                    processed["image_masks"].append(torch.stack([instance["image_masks"][cam_key] for instance in instances], axis=0))

            ### process prompt ###
            elif key == "prompt":
                cleaned_text = [instance["prompt"].strip().replace("_", " ").replace("\n", " ") for instance in instances]
                state_values_for_prompt = normalized_state_batch if normalized_state_batch is not None else state_batch_raw
                if state_values_for_prompt is not None:
                    discretized_states = np.digitize(state_values_for_prompt, bins=_STATE_DIGITIZE_BINS) - 1
                    state_strings = [
                        " ".join(map(str, discretized_state)) if discretized_state.size > 0 else ""
                        for discretized_state in discretized_states
                    ]
                else:
                    state_strings = ["" for _ in instances]

                full_prompt = [f"Task: {cleaned_text}, State: {state_string};\nAction: " for cleaned_text, state_string in zip(cleaned_text, state_strings, strict=True)]
                inputs = self.tokenizer(
                    full_prompt,
                    add_special_tokens=True,
                    truncation=True,
                    max_length=self.max_len,
                    padding=True,
                    return_tensors="pt",
                )
                processed["input_ids"], processed["attention_mask"] = inputs["input_ids"], inputs["attention_mask"].bool()

            ### append state and actions to the processed dictionary ###
            elif key == "state":
                target_state_batch = normalized_state_batch
                if target_state_batch is None and state_batch_raw is not None:
                    target_state_batch = state_batch_raw.astype(np.float32, copy=False)
                if target_state_batch is None:
                    raise KeyError("`state` key present but state batch could not be constructed.")
                processed["state"] = torch.from_numpy(target_state_batch)

            elif key == "actions":
                target_actions_batch = normalized_actions_batch
                if target_actions_batch is None and actions_batch_raw is not None:
                    target_actions_batch = actions_batch_raw.astype(np.float32, copy=False)
                if target_actions_batch is None:
                    raise KeyError("`actions` key present but actions batch could not be constructed.")
                processed["actions"] = torch.from_numpy(target_actions_batch)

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
        return actions_np