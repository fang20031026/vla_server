import copy
import json
import logging
import os
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import BatchFeature, GemmaTokenizer, ProcessorMixin

from src.trainer.trainer import register_processor
from src.utils.BaseProcessor import BaseProcessor
from src.utils.normalize import save

_STATE_DIGITIZE_BINS = np.linspace(-1.0, 1.0, 257, dtype=np.float32)[:-1]  # 256 bins
_IGNORE_INDEX = -100

# DCT token range for fast tokenizer
NUM_DCT_TOKENS = 2048
NUM_LOC_TOKENS = 1024
NUM_SEG_TOKENS = 128
NUM_DCT_PAD_TOKENS = 32
GEMMA_TOKENIZER_SIZE = 256_000
PALIGEMMA_TOKENIZER_SIZE = GEMMA_TOKENIZER_SIZE + NUM_LOC_TOKENS + NUM_SEG_TOKENS
PAD_LOC_SEG_TOKEN_RANGE = (
    PALIGEMMA_TOKENIZER_SIZE - (NUM_SEG_TOKENS + NUM_LOC_TOKENS + NUM_DCT_PAD_TOKENS),
    PALIGEMMA_TOKENIZER_SIZE,
)
DCT_TOKEN_RANGE = (PAD_LOC_SEG_TOKEN_RANGE[0] - NUM_DCT_TOKENS, PAD_LOC_SEG_TOKEN_RANGE[0])


@register_processor("pi0fast")
class Pi0FastProcessor(ProcessorMixin, BaseProcessor):
    """Processor for Pi0Fast VLA policies.

    This processor is designed for pure autoregressive action token prediction.
    Unlike Pi05Processor, it does not handle continuous actions directly during training.
    Instead, it processes action tokens for AR training and decodes them back to
    continuous actions during inference.
    """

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
        normalization_per_timestep: bool = False,
        normalization_base_path: Optional[str] = None,
        normalization_stats_share: bool = True,
        default_prompts: Optional[Dict[str, str]] = None,
        max_token_length: int = 200,
        action_tokenizer_name: str = "physical-intelligence/fast",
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
        self.normalization_per_timestep = normalization_per_timestep
        self.normalization_base_path = normalization_base_path
        self.normalization_stats_share = normalization_stats_share
        self.normalization_stats = self._load_normalization_stats(
            self.normalization_mode,
            self.normalization_base_path,
        )

        # Default prompts configuration
        self.default_prompts = default_prompts

        # Text tokenization
        self.max_token_length = max_token_length
        if tokenizer is None:
            tokenizer = GemmaTokenizer.from_pretrained("google/paligemma-3b-pt-224")

        # Action tokenizer for decoding (lazy loaded)
        self.action_tokenizer_name = action_tokenizer_name
        self._action_tokenizer = None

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
    def action_tokenizer(self):
        """Lazy load action tokenizer for decoding."""
        if self._action_tokenizer is None:
            try:
                from transformers import AutoProcessor

                self._action_tokenizer = AutoProcessor.from_pretrained(
                    self.action_tokenizer_name, trust_remote_code=True
                )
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
            "default_prompts": self.default_prompts,
            "max_token_length": self.max_token_length,
            "action_tokenizer_name": self.action_tokenizer_name,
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

        # Save tokenizer (GemmaTokenizer)
        if getattr(self, "tokenizer", None) is not None:
            self.tokenizer.save_pretrained(save_directory)

        # Prepare processor config
        config: Dict[str, Any] = copy.deepcopy(self.init_config)
        config["processor_class"] = self.__class__.__name__
        config["tokenizer_class"] = (
            self.tokenizer.__class__.__name__ if getattr(self, "tokenizer", None) is not None else None
        )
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
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs: Any) -> "Pi0FastProcessor":
        """Load processor and tokenizer from a directory."""
        processor_directory = os.path.join(pretrained_model_name_or_path, "processor")
        config_path = os.path.join(processor_directory, "processor_config.json")
        if not os.path.isfile(config_path):
            raise FileNotFoundError(
                f"Pi0FastProcessor config file not found at {config_path}. "
                "Make sure `save_pretrained` was called for this processor."
            )

        with open(config_path, "r", encoding="utf-8") as f:
            init_config: Dict[str, Any] = json.load(f)

        # Remove meta fields
        init_config.pop("processor_class", None)
        init_config.pop("tokenizer_class", None)

        # Type restoration for tuples and sequences
        if "image_resolution" in init_config and isinstance(init_config["image_resolution"], dict):
            init_config["image_resolution"] = {k: tuple(v) for k, v in init_config["image_resolution"].items()}

        if "action_valid_dim" in init_config and isinstance(init_config["action_valid_dim"], dict):
            init_config["action_valid_dim"] = {k: tuple(v) for k, v in init_config["action_valid_dim"].items()}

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
            "max_token_length",
        }
        user_overrides = {k: v for k, v in kwargs.items() if k in allowed_override_keys}
        init_config.update(user_overrides)

        return cls(tokenizer=tokenizer, **init_config)

    # ---------- Transform pipelines ----------
    def build_input_transforms(self) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
        """Build the per-sample input transform pipeline.

        For Pi0Fast, we only need:
        - Image transform (resize, augmentation, normalization)
        - State select and pad
        - State normalization (for encoding to prompt)
        """
        state_key = self.key_mapping["state"]

        # Image transform (resize, augmentation, normalization)
        image_transform = self.create_image_transform(
            images_mapping=self.key_mapping["images"],
            image_resolution=self.image_resolution,
            image_augmentation=self.image_augmentation,
            rescale_to_minus_one_one=True,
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

        transforms_list = [
            image_transform,
            select_pad_transform,
            normalize_transform,
        ]

        # Add default prompt transform if configured
        if self.default_prompts is not None:
            default_prompt_transform = self.create_default_prompt_transform(
                default_prompts=self.default_prompts,
                prompt_key=self.key_mapping.get("prompt", "prompt"),
            )
            transforms_list.append(default_prompt_transform)

        return self.compose_transforms(transforms_list)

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
        """Generate mock observation that matches the pi0fast model's input format."""
        obs = {}
        image_keys = self.key_mapping.get("images", [])
        for img_key in image_keys:
            if img_key in self.image_resolution:
                H, W = self.image_resolution[img_key]
                obs[img_key] = np.zeros((3, H, W), dtype=np.float32)

        state_dim = self.action_max_dim
        if self.action_valid_dim:
            state_dim = max(end for _, end in self.action_valid_dim.values())
        obs["state"] = np.zeros(state_dim, dtype=np.float32)
        obs["prompt"] = "This is a fake prompt"
        return obs

    def __call__(self, instances: Sequence[Dict[str, Any]]) -> BatchFeature:
        """Pack a list of raw instances into a BatchFeature for the model.

        For Pi0Fast (pure AR training):
        - Images are processed as usual
        - State is encoded into the prompt string
        - Action tokens are concatenated to input_ids
        - Labels are created for AR training
        """
        if not instances:
            raise ValueError("Pi0FastProcessor.__call__ received an empty instances list.")

        state_key = self.key_mapping["state"]
        prompt_key = self.key_mapping["prompt"]
        action_token_key = self.key_mapping.get("action_token")

        # Build reversible mapping for image keys
        images_mapping = dict(self.key_mapping["images"])
        reverse_images_mapping = {v: k for k, v in images_mapping.items()}

        processed: Dict[str, Any] = {}

        # State tensor (only used for prompt encoding, not passed to model)
        state_tensor = torch.stack([inst[state_key] for inst in instances], dim=0)

        # Images and image masks
        processed["images"] = [
            torch.stack([instance[key] for instance in instances], dim=0)
            for key in reverse_images_mapping
            if key in instances[0]
        ]
        processed["image_masks"] = [
            torch.stack([instance[f"{key}_mask"] for instance in instances], dim=0)
            for key in reverse_images_mapping
            if key in instances[0]
        ]

        # Prompt field
        cleaned_texts = [inst[prompt_key].strip().replace("_", " ").replace("\n", " ") for inst in instances]

        # Generate state strings (discretized state for prompt)
        discretized_states = np.digitize(state_tensor, bins=_STATE_DIGITIZE_BINS) - 1
        state_strings = [" ".join(map(str, ds)) if ds.size > 0 else "" for ds in discretized_states]

        # Combine into full prompts: Task: {text}, State: {state};\nAction:
        full_prompt = [
            f"Task: {text}, State: {state};\nAction: " for text, state in zip(cleaned_texts, state_strings, strict=True)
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

        # Handle action tokens for AR training
        if self.is_train and action_token_key is not None and action_token_key in instances[0]:
            action_tokens = [inst[action_token_key] for inst in instances]
            
            # Concatenate: prompt + action_tokens + EOS, with total length limit
            input_ids_list = [
                torch.cat(
                    [
                        input_ids_list[i],
                        action_tokens[i][: max(0, self.max_token_length - prompt_lengths[i] - 1)],  # -1 for EOS
                        torch.tensor([self.tokenizer.eos_token_id], dtype=torch.long),
                    ],
                    dim=0,
                )
                for i in range(len(instances))
            ]

            # Create labels for AR loss (mask prompt positions with -100)
            labels_list = [ids.clone() for ids in input_ids_list]
            for i in range(len(instances)):
                prompt_len = prompt_lengths[i]
                labels_list[i][:prompt_len] = _IGNORE_INDEX

            processed["labels"] = torch.nn.utils.rnn.pad_sequence(
                labels_list,
                batch_first=True,
                padding_value=_IGNORE_INDEX,
            )

        processed["input_ids"] = torch.nn.utils.rnn.pad_sequence(
            input_ids_list,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        )
        processed["attention_mask"] = (processed["input_ids"] != self.tokenizer.pad_token_id).bool()

        return BatchFeature(data=processed)

    # ---------- Post-processing ----------
    def decode_action_tokens(self, action_tokens: torch.Tensor) -> np.ndarray:
        """Decode action tokens to continuous action values.

        Args:
            action_tokens: Token IDs in PaliGemma range [DCT_TOKEN_RANGE[0], DCT_TOKEN_RANGE[1])

        Returns:
            Continuous action values as numpy array [batch, timesteps, action_dim]
        """
        if self.action_tokenizer is None:
            raise RuntimeError(
                f"Action tokenizer '{self.action_tokenizer_name}' not available. "
                "Please install it with: pip install transformers"
            )

        # Convert PaliGemma token IDs to fast tokenizer IDs
        # PaliGemma range: [DCT_TOKEN_RANGE[0], DCT_TOKEN_RANGE[1])
        # Fast tokenizer range: [0, NUM_DCT_TOKENS)
        if isinstance(action_tokens, torch.Tensor):
            action_tokens = action_tokens.cpu().numpy()

        # Filter out special tokens (EOS, PAD) and convert to fast tokenizer range
        decoded_actions = []
        for tokens in action_tokens:
            # Filter valid DCT tokens
            valid_mask = (tokens >= DCT_TOKEN_RANGE[0]) & (tokens < DCT_TOKEN_RANGE[1])
            valid_tokens = tokens[valid_mask]

            if len(valid_tokens) == 0:
                # No valid tokens, return zeros
                decoded_actions.append(np.zeros((1, self.action_max_dim), dtype=np.float32))
                continue

            # Convert to fast tokenizer range
            fast_tokens = valid_tokens - DCT_TOKEN_RANGE[0]

            # Decode using fast tokenizer
            try:
                # The fast tokenizer decode method returns continuous actions
                actions = self.action_tokenizer.decode(fast_tokens.tolist())
                decoded_actions.append(np.array(actions, dtype=np.float32))
            except Exception as e:
                logging.warning(f"Failed to decode action tokens: {e}")
                decoded_actions.append(np.zeros((1, self.action_max_dim), dtype=np.float32))

        return np.stack(decoded_actions, axis=0)

    def post_process(
        self,
        action_tokens: torch.Tensor,
        state: np.ndarray | torch.Tensor,
        dataset_name: str,
    ) -> np.ndarray:
        """Decode action tokens and restore to absolute action space.

        Args:
            action_tokens: Generated action token IDs
            state: Current robot state (for delta action restoration)
            dataset_name: Name of the dataset (for normalization stats)

        Returns:
            Continuous action values in absolute space as numpy array
        """
        # Step 1: Decode action tokens to continuous values
        actions = self.decode_action_tokens(action_tokens)
        actions = torch.from_numpy(actions)

        if isinstance(state, np.ndarray):
            state = torch.from_numpy(state)

        output = {
            "actions": actions.cpu(),
            "state": state.float().cpu(),
            "dataset_name": dataset_name,
        }

        # Step 2: Apply output transforms (unnormalize → restore delta → remove padding)
        output = self.output_transforms(output)

        return output["actions"].cpu().numpy()
