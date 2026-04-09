import copy
import json
import logging
from pathlib import Path
from typing import Any, Callable, ClassVar, Literal, Sequence

import numpy as np
import torch
from transformers import BatchFeature, GemmaTokenizer, ProcessorMixin

from src.trainer.trainer import register_processor
from src.utils.BaseProcessor import BaseProcessor
from src.utils.normalize import save

_STATE_DIGITIZE_BINS = np.linspace(-1.0, 1.0, 257, dtype=np.float32)[:-1]  # 256 bins
_IGNORE_INDEX = -100

@register_processor("pi05")
class Pi05Processor(ProcessorMixin, BaseProcessor):
    """Processor for Pi05 VLA policies."""

    attributes: ClassVar[list[str]] = ["tokenizer"]
    tokenizer_class: str = "GemmaTokenizer"

    def __init__(
        self,
        key_mapping: dict[str, Any],
        image_resolution: dict[str, tuple[int, int]] | None = None,
        image_augmentation: dict[str, dict[str, Any]] | None = None,
        action_valid_dim: dict[str, tuple[int, int]] | None = None,
        action_max_dim: int = 32,
        action_mode: Literal["delta_so3", "delta_joints", "absolute"] = "delta_so3",
        action_delta_mask: Sequence[int] | None = None,
        action_axis: Literal["self", "base", "torso"] = "self",
        # state_axis: Literal["base", "torso", "abstorso"] = "base",
        ##############################################################################
        state_axis: Literal["base", "torso", "self", "abstorso"] = "base",
        ##############################################################################
        normalization_mode: Literal["mean_std", "quantile", "none"] | dict[str, str] = "none",
        normalization_per_timestep: bool = False,
        normalization_base_path: str | None = None,
        normalization_stats_share: bool = True,
        default_prompts: dict[str, str] | None = None,
        max_token_length: int = 200,
        tokenizer: GemmaTokenizer | None = None,
        phase: Literal["train", "eval"] = "train",
        **kwargs: Any,
    ) -> None:
        image_transforms = kwargs.pop("image_transforms", None)
        action_space = kwargs.pop("action_space", None)
        ##############################################################################
        
        state_source_config = None
        action_source_config = None
        target_config = None
        resolved_max_dim = None

        if isinstance(action_space, dict):
            state_source_config, action_source_config, target_config, resolved_max_dim = self.resolve_action_space(action_space)

        if resolved_max_dim is not None:
            action_max_dim = resolved_max_dim

        # 兼容旧配置：如果没给 action_space，继续用 action_valid_dim 兜底
        if action_valid_dim is None and target_config is not None:
            action_valid_dim = {k: tuple(v) for k, v in target_config.items()}
        ##############################################################################

        if image_resolution is None:
            image_keys = list((key_mapping or {}).get("images", {}).keys())
            if isinstance(image_transforms, dict):
                image_keys = list(image_transforms.keys()) or image_keys
            image_resolution = {k: (224, 224) for k in image_keys}

        if image_augmentation is None:
            image_augmentation = {}

        if action_valid_dim is None and isinstance(action_space, dict):
            legacy_target = action_space.get("target", {})
            if isinstance(legacy_target, dict):
                action_valid_dim = {
                    k: tuple(v) for k, v in legacy_target.items()
                    if isinstance(v, (list, tuple)) and len(v) == 2
                }

        if action_valid_dim is None:
            raise TypeError(
                "Pi05Processor requires `action_valid_dim`. "
                "Legacy configs can provide it via `action_space.target`."
            )

        if action_delta_mask is None and isinstance(action_space, dict):
            mask_parts: list[tuple[int, int, bool]] = []
            source_cfg = action_space.get("action_source") or action_space.get("state_source")
            if isinstance(source_cfg, dict):
                for part_cfg in source_cfg.values():
                    if not isinstance(part_cfg, dict):
                        continue
                    dim = part_cfg.get("dim")
                    if not isinstance(dim, (list, tuple)) or len(dim) != 2:
                        continue
                    start, end = int(dim[0]), int(dim[1])
                    if end <= start:
                        continue
                    mask_parts.append((start, end, bool(part_cfg.get("delta", True))))

            if mask_parts:
                mask_parts.sort(key=lambda x: x[0])
                action_delta_mask = [
                    (end - start) if is_delta else -(end - start)
                    for start, end, is_delta in mask_parts
                ]

        if isinstance(normalization_mode, dict):
            normalization_mode = (
                normalization_mode.get("actions")
                or normalization_mode.get("state")
                or "none"
            )

        self.phase = phase
        self.key_mapping = copy.deepcopy(key_mapping)
        self.image_resolution = copy.deepcopy(image_resolution)
        self.image_augmentation = copy.deepcopy(image_augmentation)
        self.action_valid_dim = copy.deepcopy(action_valid_dim)
        self.action_max_dim = action_max_dim
        ##############################################################################
        self.state_source_config = copy.deepcopy(state_source_config) if state_source_config is not None else None
        self.action_source_config = copy.deepcopy(action_source_config) if action_source_config is not None else None
        self.target_config = copy.deepcopy(target_config) if target_config is not None else None
        ##############################################################################
        self.action_mode = action_mode
        self.action_delta_mask = tuple(action_delta_mask) if action_delta_mask else None
        self.state_axis = state_axis
        self.action_axis = action_axis
        self.normalization_mode = normalization_mode
        self.normalization_per_timestep = normalization_per_timestep
        self.normalization_base_path = normalization_base_path
        self.normalization_stats_share = normalization_stats_share
        self.normalization_stats = self._load_normalization_stats(
            normalization_mode, normalization_base_path
        )
        self.default_prompts = default_prompts
        self.max_token_length = max_token_length

        if tokenizer is None:
            tokenizer = GemmaTokenizer.from_pretrained("google/paligemma-3b-pt-224")

        self.input_transforms = self.build_input_transforms()
        self.output_transforms = self.build_output_transforms()

        super().__init__(tokenizer)

    # ---------- Convenience properties ----------
    @property
    def is_train(self) -> bool:
        """Return True if processor is in training phase."""
        return self.phase == "train"

    ##############################################################################
    @staticmethod
    def resolve_action_space(
        action_space: dict[str, Any],
    ) -> tuple[
        dict[str, Any] | None,
        dict[str, Any] | None,
        dict[str, tuple[int, int]] | None,
        int | None,
    ]:
        """Normalize action_space config into the pieces used by the processor."""
        if not isinstance(action_space, dict):
            return None, None, None, None

        state_source = action_space.get("state_source")
        action_source = action_space.get("action_source")
        target = action_space.get("target")
        max_dim = action_space.get("max_dim")

        normalized_target = None
        if isinstance(target, dict):
            normalized_target = {}
            for key, value in target.items():
                if not isinstance(value, (list, tuple)) or len(value) != 2:
                    raise ValueError(f"Invalid target range for '{key}': {value}")
                start, end = int(value[0]), int(value[1])
                normalized_target[key] = (start, end)

        resolved_max_dim = int(max_dim) if max_dim is not None else None

        return (
            copy.deepcopy(state_source) if isinstance(state_source, dict) else None,
            copy.deepcopy(action_source) if isinstance(action_source, dict) else None,
            normalized_target,
            resolved_max_dim,
        )
    ##############################################################################

    @property
    def init_config(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of the processor initialization config."""
        return {
            "key_mapping": self.key_mapping,
            "image_resolution": self.image_resolution,
            "image_augmentation": self.image_augmentation,
            "action_valid_dim": self.action_valid_dim,
            "action_max_dim": self.action_max_dim,
            ##############################################################################
            "action_space": (
                {
                    "state_source": self.state_source_config,
                    "action_source": self.action_source_config,
                    "target": self.target_config,
                    "max_dim": self.action_max_dim,
                }
                if self.state_source_config is not None and self.action_source_config is not None and self.target_config is not None
                else None
            ),
            ##############################################################################
            "action_mode": self.action_mode,
            "action_delta_mask": list(self.action_delta_mask) if self.action_delta_mask else None,
            "state_axis": self.state_axis,
            "action_axis": self.action_axis,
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
        processor_dir = Path(save_directory) / "processor"
        processor_dir.mkdir(parents=True, exist_ok=True)

        if getattr(self, "tokenizer", None) is not None:
            self.tokenizer.save_pretrained(str(processor_dir))

        config = copy.deepcopy(self.init_config)
        config["processor_class"] = self.__class__.__name__
        config["tokenizer_class"] = (
            self.tokenizer.__class__.__name__
            if getattr(self, "tokenizer", None) is not None
            else None
        )
        config["normalization_base_path"] = str(processor_dir / "norm_stats")

        config_path = processor_dir / "processor_config.json"
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2))
        logging.info(f"processor config file saved in {processor_dir}/processor_config.json")

        if getattr(self, "normalization_stats", None):
            norms_root = processor_dir / "norm_stats"
            norms_root.mkdir(parents=True, exist_ok=True)
            for group_name, stats_dict in self.normalization_stats.items():
                if not stats_dict:
                    continue
                group_dir = norms_root / group_name
                group_dir.mkdir(parents=True, exist_ok=True)
                save(group_dir, stats_dict, norm_name="norm_stats.json")
            logging.info(f"normalization stats saved in {processor_dir}/norm_stats/")

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs: Any) -> "Pi05Processor":
        """Load processor and tokenizer from a directory."""
        processor_dir = Path(pretrained_model_name_or_path) / "processor"
        config_path = processor_dir / "processor_config.json"

        if not config_path.is_file():
            raise FileNotFoundError(
                f"Pi05Processor config file not found at {config_path}. "
                "Make sure `save_pretrained` was called for this processor."
            )

        init_config: dict[str, Any] = json.loads(config_path.read_text())
        init_config.pop("processor_class", None)
        init_config.pop("tokenizer_class", None)

        # Restore tuple types from JSON lists
        for key in ("image_resolution", "action_valid_dim"):
            if key in init_config and isinstance(init_config[key], dict):
                init_config[key] = {k: tuple(v) for k, v in init_config[key].items()}

        if init_config.get("action_delta_mask") is not None:
            init_config["action_delta_mask"] = tuple(init_config["action_delta_mask"])

        tokenizer = kwargs.pop("tokenizer", None)
        if tokenizer is None:
            tokenizer = GemmaTokenizer.from_pretrained(str(processor_dir))

        norms_root = processor_dir / "norm_stats"
        if norms_root.exists():
            init_config["normalization_base_path"] = str(norms_root)

        allowed_override_keys = {"phase", "key_mapping", "normalization_base_path", "max_token_length"}
        user_overrides = {k: v for k, v in kwargs.items() if k in allowed_override_keys}
        init_config.update(user_overrides)

        return cls(tokenizer=tokenizer, **init_config)

    # ---------- Transform pipelines ----------
    def build_input_transforms(self) -> Callable[[dict[str, Any]], dict[str, Any]]:
        """Build the per-sample input transform pipeline."""
        state_key = self.key_mapping["state"]
        actions_key = self.key_mapping.get("actions")

        image_transform = self.create_image_transform(
            images_mapping=self.key_mapping["images"],
            image_resolution=self.image_resolution,
            image_augmentation=self.image_augmentation,
            rescale_to_minus_one_one=True,
            phase=self.phase,
        )

        input_field_keys = [state_key]
        if self.is_train and actions_key:
            input_field_keys.append(actions_key)

        select_pad_transform = self.create_select_pad_transform(
            field_keys=input_field_keys,
            action_valid_dim=self.action_valid_dim,
            action_max_dim=self.action_max_dim,
        )

        if self.state_source_config is not None and self.action_source_config is not None:
            action_mode_transform = self.create_action_transform(
                mode="apply",
                state_key=state_key,
                actions_key=actions_key if self.is_train else None,
                state_source_config=self.state_source_config,
                action_source_config=self.action_source_config,
                target_config=self.target_config,
            )
        else:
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

        norm_field_mapping: dict[str, str] = {"state": state_key}
        if self.is_train and actions_key:
            norm_field_mapping["actions"] = actions_key

        normalize_transform = self.create_normalize_transform(
            field_mapping=norm_field_mapping,
            normalization_stats=self.normalization_stats,
            normalization_stats_share=self.normalization_stats_share,
            mode=self.normalization_mode,
        )

        transforms_list = [
            image_transform,
            select_pad_transform,
            action_mode_transform,
            normalize_transform,
        ]

        if self.default_prompts is not None:
            default_prompt_transform = self.create_default_prompt_transform(
                default_prompts=self.default_prompts,
                prompt_key=self.key_mapping.get("prompt", "prompt"),
            )
            transforms_list.append(default_prompt_transform)

        return self.compose_transforms(transforms_list)

    def build_output_transforms(self) -> Callable[[dict[str, Any]], dict[str, Any]]:
        """Build the output transform pipeline (unnorm -> restore delta -> remove padding)."""
        unnormalize_transform = self.create_unnormalize_transform(
            field_mapping={"actions": "actions"},
            normalization_stats=self.normalization_stats,
            normalization_stats_share=self.normalization_stats_share,
            mode=self.normalization_mode,
        )

        if self.state_source_config is not None and self.action_source_config is not None:
            restore_transform = self.create_action_transform(
                mode="restore",
                state_key="state",
                actions_key="actions",
                state_source_config=self.state_source_config,
                action_source_config=self.action_source_config,
                target_config=self.target_config,
            )
        else:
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

        remove_padding_transform = self.create_remove_padding_transform(
            field_keys=["actions"],
            action_valid_dim=self.action_valid_dim,
        )

        return self.compose_transforms([
            unnormalize_transform,
            restore_transform,
            remove_padding_transform,
        ])

    def build_action_prefix_transforms(self) -> Callable[[dict[str, Any]], dict[str, Any]]:
        """Build the transform pipeline for converting absolute actions to normalized delta actions.

        Used for RTC (Real-Time Chunking) to prepare action_prefix.
        Pipeline: select_pad → action_mode (apply) → normalize

        Expected sample format: {"state": np.ndarray, "actions": np.ndarray}

        Returns:
            Composed transform function that takes sample dict and modifies it in-place.
        """
        state_key = "state"
        actions_key = "actions"

        select_pad_transform = self.create_select_pad_transform(
            field_keys=[state_key, actions_key],
            action_valid_dim=self.action_valid_dim,
            action_max_dim=self.action_max_dim,
        )

        if self.state_source_config is not None and self.action_source_config is not None:
            action_mode_transform = self.create_action_transform(
                mode="apply",
                state_key=state_key,
                actions_key=actions_key,
                state_source_config=self.state_source_config,
                action_source_config=self.action_source_config,
                target_config=self.target_config,
            )
        else:
            action_mode_transform = self.create_action_transform(
                mode="apply",
                state_key=state_key,
                actions_key=actions_key,
                action_mode=self.action_mode,
                action_delta_mask=self.action_delta_mask,
                state_axis=self.state_axis,
                action_axis=self.action_axis,
                action_valid_dim=self.action_valid_dim,
            )

        normalize_transform = self.create_normalize_transform(
            field_mapping={"actions": actions_key},
            normalization_stats=self.normalization_stats,
            normalization_stats_share=self.normalization_stats_share,
            mode=self.normalization_mode,
        )

        return self.compose_transforms([
            select_pad_transform,
            action_mode_transform,
            normalize_transform,
        ])

    # ---------- Batch packing ----------
    def generate_mock_observation(self) -> dict[str, Any]:
        """Generate mock observation that matches the pi05 model's input format."""
        obs = {}
        for img_key in self.key_mapping.get("images", []):
            if img_key in self.image_resolution:
                H, W = self.image_resolution[img_key]
                obs[img_key] = np.zeros((3, H, W), dtype=np.float32)

        state_dim = self.action_max_dim
        if self.action_valid_dim:
            state_dim = max(end for _, end in self.action_valid_dim.values())

        obs["state"] = np.zeros(state_dim, dtype=np.float32)
        obs["prompt"] = "This is a fake prompt"
        return obs

    def __call__(self, instances: Sequence[dict[str, Any]]) -> BatchFeature:
        """Pack a list of raw instances into a BatchFeature for the model."""
        if not instances:
            raise ValueError("Pi05Processor.__call__ received an empty instances list.")

        state_key = self.key_mapping["state"]
        actions_key = self.key_mapping.get("actions")
        prompt_key = self.key_mapping["prompt"]
        action_token_key = self.key_mapping.get("action_token")
        images_mapping = dict(self.key_mapping["images"])
        reverse_images_mapping = {v: k for k, v in images_mapping.items()}

        processed: dict[str, Any] = {
            "state": torch.stack([inst[state_key] for inst in instances], dim=0),
        }

        if self.is_train and actions_key:
            processed["actions"] = torch.stack([inst[actions_key] for inst in instances], dim=0)

        available_image_keys = [key for key in reverse_images_mapping if key in instances[0]]
        processed["images"] = [
            torch.stack([inst[key] for inst in instances], dim=0)
            for key in available_image_keys
        ]
        processed["image_masks"] = [
            torch.stack([inst[f"{key}_mask"] for inst in instances], dim=0)
            for key in available_image_keys
        ]

        cleaned_texts = [
            inst[prompt_key].strip().replace("_", " ").replace("\n", " ")
            for inst in instances
        ]
        discretized_states = np.digitize(processed["state"], bins=_STATE_DIGITIZE_BINS) - 1
        state_strings = [
            " ".join(map(str, ds)) if ds.size > 0 else ""
            for ds in discretized_states
        ]
        full_prompt = [
            f"Task: {text}, State: {state};\nAction: "
            for text, state in zip(cleaned_texts, state_strings, strict=True)
        ]

        inputs = self.tokenizer(
            full_prompt,
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_token_length,
            padding=False,
            return_tensors=None,
        )

        input_ids_list = [torch.tensor(ids, dtype=torch.long) for ids in inputs["input_ids"]]
        prompt_lengths = [len(ids) for ids in input_ids_list]

        if self.is_train and action_token_key and action_token_key in instances[0]:
            action_tokens = [inst[action_token_key] for inst in instances]
            eos_token = torch.tensor([self.tokenizer.eos_token_id], dtype=torch.long)

            input_ids_list = [
                torch.cat([
                    input_ids_list[i],
                    action_tokens[i][:max(0, self.max_token_length - prompt_lengths[i] - 1)],
                    eos_token,
                ])
                for i in range(len(instances))
            ]

            labels_list = [ids.clone() for ids in input_ids_list]
            for i, prompt_len in enumerate(prompt_lengths):
                labels_list[i][:prompt_len] = _IGNORE_INDEX

            processed["labels"] = torch.nn.utils.rnn.pad_sequence(
                labels_list, batch_first=True, padding_value=_IGNORE_INDEX
            )

        processed["input_ids"] = torch.nn.utils.rnn.pad_sequence(
            input_ids_list, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        processed["attention_mask"] = (processed["input_ids"] != self.tokenizer.pad_token_id).bool()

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

        output = self.output_transforms({
            "actions": actions.cpu(),
            "state": state.float().cpu(),
            "dataset_name": dataset_name,
        })

        return output["actions"].cpu().numpy()
