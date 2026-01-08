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
from transformers import (
    AutoProcessor,
    BatchFeature,
    ProcessorMixin,
)

from src.trainer.trainer import register_processor
from src.utils.BaseProcessor import BaseProcessor
from src.utils.normalize import save

_IGNORE_INDEX = -100


@register_processor("rdt2vq")
class RDT2VQProcessor(ProcessorMixin, BaseProcessor):
    """Processor for RDT2-VQ VLA policies using Qwen2.5-VL backbone.

    This processor is designed for pure autoregressive action token prediction.
    Action tokens are pre-computed and stored in the dataset (via action_token field).
    The model does not need to encode actions at training time.
    """

    attributes: ClassVar[List[str]] = ["vlprocessor"]
    vlprocessor_class: str = "Qwen2_5_VLProcessor"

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
        normalization_per_timestep: bool = False,
        normalization_base_path: Optional[str] = None,
        normalization_stats_share: bool = True,
        max_token_length: int = 500,
        vlprocessor=None,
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
        self.normalization_per_timestep = normalization_per_timestep
        self.normalization_base_path = normalization_base_path
        self.normalization_stats_share = normalization_stats_share
        self.normalization_stats = self._load_normalization_stats(
            self.normalization_mode,
            self.normalization_base_path,
        )

        # RDT2VQ specific parameters
        self.max_token_length = max_token_length

        # Action tokenizer for decoding (lazy loaded)
        self._action_tokenizer = None

        # Initialize VL processor
        if vlprocessor is None:
            self.vlprocessor = AutoProcessor.from_pretrained(
                "Qwen/Qwen2.5-VL-7B-Instruct",
                use_fast=True,
                local_files_only=True
            )
        else:
            self.vlprocessor = vlprocessor

        # Build transform pipelines
        self.input_transforms = self.build_input_transforms()
        self.output_transforms = self.build_output_transforms()

        # Initialize ProcessorMixin / BaseProcessor
        super().__init__(vlprocessor=self.vlprocessor)

    # ---------- Convenience properties ----------
    @property
    def is_train(self) -> bool:
        """Return True if processor is in training phase."""
        return self.phase == "train"

    @property
    def action_tokenizer(self):
        """Lazy load action tokenizer for decoding."""
        if self._action_tokenizer is None:
            try:
                from third_parts.rdt2 import MultiVQVAE
                self._action_tokenizer = MultiVQVAE.from_pretrained(
                    "robotics-diffusion-transformer/RVQActionTokenizer"
                )
                self._action_tokenizer.eval()
            except Exception as e:
                logging.warning(f"Failed to load action tokenizer: {e}")
                self._action_tokenizer = None
        return self._action_tokenizer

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
            "normalization_per_timestep": self.normalization_per_timestep,
            "normalization_base_path": self.normalization_base_path,
            "normalization_stats_share": self.normalization_stats_share,
            "max_token_length": self.max_token_length,
        }

    @classmethod
    def register_auto(cls) -> None:
        """Register this processor for AutoProcessor."""
        cls.register_for_auto_class("AutoProcessor")

    # ---------- Saving / loading ----------
    def save_pretrained(self, save_directory: str, **kwargs: Any) -> None:
        """Save processor, vlprocessor, and normalization assets."""
        save_directory = os.path.join(save_directory, "processor")
        os.makedirs(save_directory, exist_ok=True)

        # Save vlprocessor
        if getattr(self, "vlprocessor", None) is not None:
            self.vlprocessor.save_pretrained(save_directory)

        # Prepare processor config
        config: Dict[str, Any] = copy.deepcopy(self.init_config)
        config["processor_class"] = self.__class__.__name__
        config["vlprocessor_class"] = self.vlprocessor.__class__.__name__ if getattr(self, "vlprocessor", None) is not None else None
        config["normalization_base_path"] = str(Path(save_directory) / "norm_stats")

        config_path = os.path.join(save_directory, "processor_config.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        logging.info(f"processor config file saved in {save_directory}/processor_config.json")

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
            logging.info(f"normalization stats saved in {save_directory}/norm_stats/")

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs: Any) -> "RDT2VQProcessor":
        """Load processor and vlprocessor from a directory."""
        processor_directory = os.path.join(pretrained_model_name_or_path, "processor")
        config_path = os.path.join(processor_directory, "processor_config.json")
        if not os.path.isfile(config_path):
            raise FileNotFoundError(
                f"RDT2VQProcessor config file not found at {config_path}. "
                "Make sure `save_pretrained` was called for this processor."
            )

        with open(config_path, "r", encoding="utf-8") as f:
            init_config: Dict[str, Any] = json.load(f)

        # Remove meta fields
        init_config.pop("processor_class", None)
        init_config.pop("vlprocessor_class", None)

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

        # Load vlprocessor unless explicitly provided
        vlprocessor = kwargs.pop("vlprocessor", None)
        if vlprocessor is None:
            vlprocessor = AutoProcessor.from_pretrained(processor_directory)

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

        return cls(vlprocessor=vlprocessor, **init_config)

    # ---------- Transform pipelines ----------
    def build_input_transforms(self) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
        """Build the per-sample input transform pipeline.

        For RDT2VQ with pre-computed action tokens, we only need:
        - Image transform (resize, augmentation, normalization)
        - State select and pad
        - State normalization (for encoding to prompt if needed)
        """
        state_key = self.key_mapping["state"]

        # Image transform (resize, augmentation)
        # Keep images in [0, 1] range for vlprocessor compatibility
        image_transform = self.create_image_transform(
            images_mapping=self.key_mapping["images"],
            image_resolution=self.image_resolution,
            image_augmentation=self.image_augmentation,
            rescale_to_minus_one_one=False,
            phase=self.phase,
        )

        # Select and pad state field only (no actions for AR training)
        input_field_keys = [state_key]

        select_pad_transform = self.create_select_pad_transform(
            field_keys=input_field_keys,
            action_valid_dim=self.action_valid_dim,
            action_max_dim=self.action_max_dim,
        )

        # Normalization for state only
        norm_field_mapping: Dict[str, str] = {"state": state_key}

        normalize_transform = self.create_normalize_transform(
            field_mapping=norm_field_mapping,
            normalization_stats=self.normalization_stats,
            normalization_stats_share=self.normalization_stats_share,
            mode=self.normalization_mode,
        )

        return self.compose_transforms(
            [
                image_transform,
                select_pad_transform,
                normalize_transform,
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
        """Generate mock observation that matches the RDT2VQ model's input format."""
        obs = {}
        image_keys = self.key_mapping.get('images', {})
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
        """Pack a list of raw instances into a BatchFeature for the model.

        For RDT2VQ (pure AR training with pre-computed action tokens):
        - Images are processed as usual
        - Action tokens are read from dataset and embedded into the message
        - Labels are created for AR training
        """
        if not instances:
            raise ValueError("RDT2VQProcessor.__call__ received an empty instances list.")

        first_instance = instances[0]

        # Get key mappings
        images_mapping = dict(self.key_mapping["images"])
        prompt_key = self.key_mapping["prompt"]
        action_token_key = self.key_mapping.get("action_token")

        # Check if we have action tokens (training mode)
        has_action_tokens = (
            self.is_train
            and action_token_key is not None
            and action_token_key in first_instance
        )

        # Process images - support multiple cameras
        # Images are in [0, 1] range tensor from input_transforms, vlprocessor accepts directly
        image_list = []
        for instance in instances:
            instance_images = []
            for cam_name, dataset_key in images_mapping.items():
                if dataset_key not in instance:
                    continue
                instance_images.append(instance[dataset_key])
            image_list.append(instance_images)

        # Process prompts and create messages
        text_list = []
        num_images = len(image_list[0]) if image_list else 0

        for instance in instances:
            # Create content with image placeholders for each camera
            content = []
            for _ in range(num_images):
                content.append({"type": "image"})
            content.append({"type": "text", "text": instance[prompt_key]})

            messages = [
                {
                    "role": "user",
                    "content": content,
                }
            ]

            text = self.vlprocessor.apply_chat_template(messages, add_generation_prompt=True)
            text += "<|quad_start|>"
            text_list.append(text.strip())

        # Process all texts and images with the vision-language processor
        processed = self.vlprocessor(text=text_list, images=image_list, return_tensors="pt", padding=True)

        # Handle action tokens for AR training
        if has_action_tokens:
            action_tokens_list = [inst[action_token_key] for inst in instances]

            # Get prompt lengths for masking
            prompt_lengths = [len(processed["input_ids"][i]) for i in range(len(instances))]

            # Create input_ids with action tokens appended
            input_ids_list = []
            for i in range(len(instances)):
                action_tokens = action_tokens_list[i]
                if isinstance(action_tokens, np.ndarray):
                    action_tokens = torch.from_numpy(action_tokens).long()
                elif isinstance(action_tokens, torch.Tensor):
                    action_tokens = action_tokens.long()

                # Append action tokens and quad_end token
                quad_end_token_id = self.vlprocessor.tokenizer.convert_tokens_to_ids("<|quad_end|>")
                input_ids = torch.cat([
                    processed["input_ids"][i],
                    action_tokens,
                    torch.tensor([quad_end_token_id], dtype=torch.long),
                ], dim=0)
                input_ids_list.append(input_ids)

            # Create labels for AR loss (mask prompt positions with -100)
            labels_list = []
            for i in range(len(instances)):
                labels = input_ids_list[i].clone()
                prompt_len = prompt_lengths[i]
                labels[:prompt_len] = _IGNORE_INDEX
                labels_list.append(labels)

            # Pad sequences
            processed["input_ids"] = torch.nn.utils.rnn.pad_sequence(
                input_ids_list,
                batch_first=True,
                padding_value=self.vlprocessor.tokenizer.pad_token_id,
            )
            processed["attention_mask"] = (processed["input_ids"] != self.vlprocessor.tokenizer.pad_token_id).long()
            processed["labels"] = torch.nn.utils.rnn.pad_sequence(
                labels_list,
                batch_first=True,
                padding_value=_IGNORE_INDEX,
            )

        return BatchFeature(data={**processed})

    # ---------- Post-processing ----------
    def decode_action_tokens(self, action_tokens: torch.Tensor) -> torch.Tensor:
        """Decode action tokens to continuous action values using VQ-VAE.

        Args:
            action_tokens: VQ-VAE token indices

        Returns:
            Continuous action values as tensor [batch, timesteps, action_dim]
        """
        if self.action_tokenizer is None:
            raise RuntimeError(
                "Action tokenizer not available. "
                "Please ensure third_parts/rdt2 is properly installed."
            )

        # Decode using VQ-VAE
        with torch.no_grad():
            actions = self.action_tokenizer.decode(action_tokens)

        return actions

    def post_process(
        self,
        actions: torch.Tensor,
        state: np.ndarray | torch.Tensor,
        dataset_name: str,
    ) -> np.ndarray:
        """Restore model outputs to absolute action space and return numpy array.

        Args:
            actions: Decoded continuous actions from VQ-VAE (normalized space)
            state: Current robot state (for delta action restoration)
            dataset_name: Name of the dataset (for normalization stats)

        Returns:
            Continuous action values in absolute space as numpy array
        """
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
