import torch
import logging
import numpy as np
from typing import Sequence, Dict, ClassVar, List, Optional, Union, Tuple, Any, Literal
from transformers import (
    ProcessorMixin,
    AutoProcessor,
    BatchFeature,
)

from vla.trainer.vla_trainer import register_processor
from vla.utils.BaseProcessor import (
    BaseProcessor,
    _DEFAULT_IMAGE_AUGMENTATION,
    _DEFAULT_KEY_MAPPING,
    _DEFAULT_VALID_ACTION,
)

CAMERA_NAME_MAPPING = {
    "head": "front view",
    "left wrist": "left wrist view",
    "right wrist": "right wrist view",
}

def preprocesser_call(
    processor,
    images: Optional[Union[List, Any]] = None,
    text: Optional[Union[str, List[str]]] = None,
    videos: Optional[Union[List, Any]] = None,
    padding: Union[bool, str] = False,
    truncation: Optional[bool] = None,
    max_length: Optional[int] = None,
    return_tensors: str = "pt",
) -> BatchFeature:
    """Unified preprocessing function for Wall-X model handling text, image and video inputs.

    Processes inputs into format suitable for multimodal transformer models, including:
    - Text tokenization and special token handling
    - Image/video processing through image processor
    - Attention mask and label generation
    - Padding and truncation handling

    Args:
        processor: Multimodal processor containing tokenizer and image processor
        images: Input images (PIL, numpy arrays, or torch tensors)
        text: Text or list of texts to tokenize
        videos: Input videos (numpy arrays or torch tensors)
        padding: Whether to pad sequences to same length
        truncation: Whether to truncate sequences longer than max_length
        max_length: Maximum length for truncation/padding
        return_tensors: Format for returned tensors ('pt', 'np', etc.)

    Returns:
        BatchFeature containing processed inputs with keys:
        - input_ids: Tokenized text
        - attention_mask: Attention mask for text
        - pixel_values: Processed image pixels
        - pixel_values_videos: Processed video frames
        - image_grid_thw: Image grid dimensions for LLM
        - video_grid_thw: Video grid dimensions for LLM
        - labels: Training labels with masking
    """
    # Process image inputs
    if images is not None and len(images) > 0:
        image_inputs = processor.image_processor(
            images=images, videos=None, return_tensors=return_tensors
        )
        image_grid_thw = image_inputs["image_grid_thw"]
    else:
        image_inputs = {}
        image_grid_thw = None

    # Process video inputs
    if videos is not None:
        videos_inputs = processor.image_processor(
            images=None, videos=videos, return_tensors=return_tensors
        )
        video_grid_thw = videos_inputs["video_grid_thw"]
    else:
        videos_inputs = {}
        video_grid_thw = None

    # Ensure text input is in list format
    if not isinstance(text, list):
        text = [text]

    # Process image placeholder tokens in text
    if image_grid_thw is not None:
        merge_length = processor.image_processor.merge_size**2
        index = 0
        for i in range(len(text)):
            while "<|image_pad|>" in text[i]:
                # Add bounds checking to avoid index overflow
                if index >= len(image_grid_thw):
                    print(
                        f"Warning: Number of image placeholders ({index + 1}) "
                        f"exceeds actual images ({len(image_grid_thw)}), "
                        f"skipping remaining placeholder processing"
                    )
                    break
                # Replace image placeholder with actual token count
                token_count = image_grid_thw[index].prod() // merge_length
                text[i] = text[i].replace(
                    "<|image_pad|>", "<|placeholder|>" * token_count, 1
                )
                index += 1
            text[i] = text[i].replace("<|placeholder|>", "<|image_pad|>")

    # Process video placeholder tokens in text
    if video_grid_thw is not None:
        merge_length = processor.image_processor.merge_size**2
        index = 0
        for i in range(len(text)):
            while "<|video_pad|>" in text[i]:
                # Replace video placeholder with actual token count
                token_count = video_grid_thw[index].prod() // merge_length
                text[i] = text[i].replace(
                    "<|video_pad|>", "<|placeholder|>" * token_count, 1
                )
                index += 1
            text[i] = text[i].replace("<|placeholder|>", "<|video_pad|>")

    # Tokenize complete input text
    text_inputs = processor.tokenizer(
        text,
        return_tensors=return_tensors,
        padding=padding,
        truncation=truncation,
        max_length=max_length,
    )

    # Get pad token ID for label generation
    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id

    # Generate labels for multi-turn dialogue, keeping only assistant response loss
    labels = torch.full_like(text_inputs.input_ids, -100)
    assistant_marker = "<|im_start|>assistant\n"
    im_end_token_id = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    assistant_tokens = processor.tokenizer(
        "<|im_start|>assistant\n", add_special_tokens=False
    ).input_ids

    for i in range(len(text)):
        assistant_regions = []
        parts = text[i].split(assistant_marker)

        # Process each part to determine which tokens belong to assistant responses
        # Count left padding tokens
        num_left_pads = 0
        for token_id in text_inputs.input_ids[i]:
            if token_id == pad_token_id:
                num_left_pads += 1
            else:
                break
        current_pos = num_left_pads

        for j, part in enumerate(parts):
            part_tokens = processor.tokenizer(part, add_special_tokens=False).input_ids
            if j == 0:
                # First part is system prompt or user question, all labels are -100
                current_pos += len(part_tokens)
                continue

            # From second part onwards, each part starts with assistant response
            for k in range(current_pos + 1, len(text_inputs.input_ids[i])):
                if text_inputs.input_ids[i][k] == im_end_token_id:
                    assistant_regions.append(
                        (current_pos + len(assistant_tokens), k + 2)
                    )
                    break
            current_pos += len(part_tokens) + 3

        # Set labels for assistant response regions
        for start, end in assistant_regions:
            labels[i][start:end] = text_inputs.input_ids[i][start:end]

    # Mask special action tokens in labels
    action_token_id = processor.tokenizer.encode("<|action|>")[0]
    propri_token_id = processor.tokenizer.encode("<|propri|>")[0]
    labels[labels == action_token_id] = -100
    labels[labels == propri_token_id] = -100
    labels[labels == processor.tokenizer.pad_token_id] = -100

    # Set labels to None if all are invalid to skip cross entropy loss
    if (labels != -100).any().item():
        text_inputs["labels"] = labels
    else:
        text_inputs["labels"] = None

    return BatchFeature(data={**text_inputs, **image_inputs, **videos_inputs})

@register_processor("wall_x")
class WallXProcessor(ProcessorMixin, BaseProcessor):
    """
    A processor for Wall-X model.
    """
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
        state_axis: Literal["base", "torso"] = "base",
        action_axis: Literal["self", "state"] = "self",
        normalization_mode: Literal["mean_std", "quantile", "none"] = "quantile",
        normalization_base_path: str = None,
        normalization_dataset_names: List[str] = ["astribot"],
        share_normalization_stats: bool = False,
        max_len: int = 768,
        vl_processor: Optional[ProcessorMixin] = None,
        aciont_tokenizer_path: Optional[str] = None,
        phase: Literal["train", "eval"] = "train",
        **kwargs
    ):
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

        
        # vision language processor
        self.max_len = max_len
        if vl_processor is None:
            vl_processor = AutoProcessor.from_pretrained(
                "x-square-robot/wall-oss-fast",
                use_fast=True,
                local_files_only=True,
            )

        # action tokenizer
        if aciont_tokenizer_path:
            self.action_tokenizer = AutoProcessor.from_pretrained(
                    aciont_tokenizer_path,
                    trust_remote_code=True
                )
            logging.info(f"Loading fast action tokenizer from {aciont_tokenizer_path}")
        else:
            self.action_tokenizer = None
        super().__init__(vl_processor, **kwargs)

    def get_wallx_normal_text(
        self,
        instruction: str,
        action_chunk_size: int,
        cam_mapping: Optional[List[str]] = None,
        ) -> Tuple[str, bool]:
        """Construct complete multimodal prompt text for Wall-X model.

        Formats input using special tokens including:
        - System message
        - User observations (with image placeholders)
        - Task instructions
        - Proprioception prompts
        - Assistant responses (with action tokens)

        Args:
            instruction_info: Dictionary containing instruction components
            action_chunk_size: Number of action tokens to generate
            cam_mapping: Camera name mapping dictionary
            generate_subtask_ratio: Probability of generating subtask instead of actions

        Returns:
            Tuple of (formatted_prompt_text, is_subtask_generation)
        """

        # Special tokens for formatting
        role_start_symbol = "<|im_start|>"
        role_end_symbol = "<|im_end|>"
        vision_start_symbol = "<|vision_start|>"
        vision_end_symbol = "<|vision_end|>"
        image_pad_symbol = "<|image_pad|>"
        propri_symbol = "<|propri|>"
        action_symbol = "<|action|>"
        action_fast_symbol = "<|action_fast|>"

        prologue = (
            f"{role_start_symbol}system\nYou are a helpful assistant.{role_end_symbol}\n"
        )

        # User request with observation
        user_request = f"{role_start_symbol}user\nObservation:"
        if cam_mapping:
            for cam_name in cam_mapping:
                view_name = CAMERA_NAME_MAPPING.get(cam_name, cam_name)
                user_request += f" {view_name}: {vision_start_symbol}{image_pad_symbol}{vision_end_symbol}"
        user_request += "\nInstruction:"
        text_prompt = f"\nPredict the next action in robot action.\nProprioception: {propri_symbol}\n"
        user_message = f"{user_request} {instruction}{text_prompt}{role_end_symbol}\n"
        assistant_output = f"{role_start_symbol}assistant\n{action_fast_symbol}{role_end_symbol}\n{action_symbol * action_chunk_size}"

        complete_text = prologue + user_message + assistant_output

        return complete_text

    def get_action_tokens(self, normalized_actions: Union[torch.Tensor, List]) -> List[List[str]]:
        """Convert normalized actions to action token strings.

        Args:
            normalized_actions: Normalized action arrays/tensors
            action_tokenizer: Tokenizer for converting actions to tokens

        Returns:
            List of action token string lists for each sample
        """
        if isinstance(normalized_actions, torch.Tensor):
            normalized_actions = normalized_actions.cpu().numpy()

        all_action_tokens = []
        for i in range(len(normalized_actions)):
            if isinstance(normalized_actions[i], torch.Tensor):
                normalized_actions[i] = normalized_actions[i].cpu().numpy()

            token_id = self.action_tokenizer(normalized_actions[i])
            action_tokens = [f"<|action_token_{j}|>" for j in token_id[0]]
            all_action_tokens.append(action_tokens)

        return all_action_tokens

    def pad_action_token_strs(
        self,
        actions_token_lists: List[List[str]], pad_token: str = "<|endoftext|>"
    ) -> List[str]:
        """Pad action token lists to same length and join as strings.

        Args:
            actions_token_lists: List of action token lists for each sample
            pad_token: Token used for padding

        Returns:
            List of padded action token strings
        """
        max_len = max(len(tokens) for tokens in actions_token_lists)
        padded_action_strs = []

        for tokens in actions_token_lists:
            padded_tokens = (
                tokens + ["<|im_end|>\n"] + [pad_token] * (max_len - len(tokens))
            )
            padded_action_strs.append("".join(padded_tokens))

        return padded_action_strs

    def replace_action_token(
        self,
        text: List[str],
        norm_action: Optional[torch.Tensor],
    ) -> List[str]:
        """Replace action placeholders in text with actual action tokens.

        Args:
            text: List of text strings with action placeholders
            norm_action: Normalized action tensors
            action_tokenizer: Tokenizer for converting actions to tokens
            dataset_names: Names of datasets for each sample
            dof_masks: Masks for degrees of freedom

        Returns:
            List of text strings with action tokens replaced
        """
        if self.action_tokenizer is not None and norm_action is not None:
            # Convert to action tokens and pad
            actions_fast_tokens = self.get_action_tokens(norm_action)
            actions_fast_token_strs = self.pad_action_token_strs(actions_fast_tokens)

            # Replace action placeholders with actual tokens
            actions_fast_token_idx = 0
            for i in range(len(text)):
                if "<|action_fast|>" in text[i]:
                    text[i] = text[i].replace(
                        "<|action_fast|><|im_end|>\n",
                        actions_fast_token_strs[actions_fast_token_idx],
                    )
                    actions_fast_token_idx += 1

            # Remove remaining action placeholders
            text = [t.replace("<|action|>", "") for t in text]
        else:
            # Remove action placeholders when no tokenizer available
            text = [t.replace("<|action_fast|><|im_end|>\n", "") for t in text]

        return text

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

        ### normalize state and actions ###
        normalized_state_batch = self._normalize_field_batch(
            state_batch,
            "state",
            instances,
            stats_map=self.normalization_stats,
            shared_stats=self._shared_stats,
            mode=self.normalization_mode,
        )
        normalized_state_batch = torch.from_numpy(normalized_state_batch.astype(np.float32, copy=False))
        if normalized_state_batch.dim() == 2:
            normalized_state_batch = normalized_state_batch.unsqueeze(1)
        agent_pos_mask = (~torch.isnan(normalized_state_batch)).float()
        normalized_state_batch.nan_to_num_(nan=0.0)
        processed["proprioception"] = normalized_state_batch
        processed["agent_pos_mask"] = agent_pos_mask

        if self.phase == "train":
            normalized_actions_batch = self._normalize_field_batch(
                actions_batch,
                "actions",
                instances,
                stats_map=self.normalization_stats,
                shared_stats=self._shared_stats,
                mode=self.normalization_mode,
            )
            normalized_actions_batch = torch.from_numpy(normalized_actions_batch.astype(np.float32, copy=False))
            if normalized_actions_batch.dim() == 2:
                normalized_actions_batch = normalized_actions_batch.unsqueeze(1)
            dof_mask = (~torch.isnan(normalized_actions_batch)).float()
            normalized_actions_batch.nan_to_num_(nan=0.0)
            processed["action_chunk"] = normalized_actions_batch
            processed["dof_mask"] = dof_mask
        
        images_input = []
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
                    )
                )
                resized_image = self.resize_with_pad(image_batch, target_size)
                if self.phase == "train" and canonical_key in self.image_transform:
                    resized_image = self.image_transform[canonical_key](resized_image)
                images_input.append(resized_image)

            ### process prompt ###
            elif key == prompt_key:
                processed["text"] = [self.get_wallx_normal_text(instance[prompt_key], 32, images_key) for instance in instances]
                processed["text"] = self.replace_action_token(
                    processed["text"],
                    processed["action_chunk"]
                )

        # transform images into List[List[cam_1, cam_2, ...]]
        batch_size = images_input[0].shape[0]
        images_nested: List[List[torch.Tensor]] = [[] for _ in range(batch_size)]
        for cam_images in images_input:
            for batch_idx in range(batch_size):
                images_nested[batch_idx].append(cam_images[batch_idx])

        inputs = preprocesser_call(
            processor=self.vl_processor,
            images=images_nested,
            text=processed.pop("text"),
            videos=None,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=self.max_len,
        )

        action_token_id = self.vl_processor.tokenizer.convert_tokens_to_ids("<|action|>")
        processed["moe_token_types"] = inputs.input_ids == action_token_id  # Gating token types

        processed.update(inputs)

        return BatchFeature(data={**processed})
