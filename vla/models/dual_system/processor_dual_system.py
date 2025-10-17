import re
import torch
import logging
import numpy as np
from typing import Sequence, Dict, Union, List
from transformers import ProcessorMixin, BatchFeature, AutoProcessor, GemmaTokenizer

class Pi05Tokenizer:
    def __init__(self, max_len: int = 256, fast_tokenizer_path: Union[str, List[str]] = "local_tokenizer"):
        self._max_len = max_len

        self._paligemma_tokenizer = GemmaTokenizer.from_pretrained(
            "google/paligemma-3b-pt-224",
            local_files_only=True,
        )

        # Instantiate FAST tokenizer
        print(f"Loading FAST tokenizer from {fast_tokenizer_path}")
        if type(fast_tokenizer_path) == str:
            print(f"Loading FAST tokenizer from {fast_tokenizer_path}")
            self._fast_tokenizer = AutoProcessor.from_pretrained(fast_tokenizer_path, trust_remote_code=True, local_files_only=True)
        else:
            self._fast_tokenizer = []
            for path_i in fast_tokenizer_path:
                print(f"Loading FAST tokenizer from {path_i}")
                self._fast_tokenizer.append(AutoProcessor.from_pretrained(path_i, trust_remote_code=True, local_files_only=True))
        
        self._fast_skip_tokens = 128  # Skip last 128 tokens in PaliGemma vocab since they are special tokens
        self.fast_tokenizer_path = fast_tokenizer_path

    # 将action token映射为paligemma token的最后几个token
    def _act_tokens_to_paligemma_tokens(self, tokens: np.ndarray | list[int]) -> np.ndarray:
        if isinstance(tokens, list):
            tokens = np.array(tokens)
        return self._paligemma_tokenizer.vocab_size - 1 - self._fast_skip_tokens - tokens

    # prompt is raw vla prompt, high_prompt is the high-level prompt, low_prompt is the low-level prompt
    def tokenize(self, prompt: str, state: np.ndarray, actions: np.ndarray | None = None):
        # print(f"prompt: {prompt}, state: {state}, actions: {actions is None}")
        # -2 for state, -1 for non-head img, 0 for normal prefix, 1 for bbox, 2 for fast action, 3 for padding
        token_type_mask = []

        # tokenize high_prompt with PaliGemma tokenizer
        cleaned_text = prompt.strip().replace("_", " ").replace("\n", " ")
        
        # Convention: state gets discretized into 256 discrete bins (assumed range after normalization: [-1, 1])
        discretized_state = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
        state_str = " ".join(map(str, discretized_state))

        # # Convention: prefix includes prompt and string-representation of state, followed by ';'
        prompt_tokens = self._paligemma_tokenizer.encode(f"Task: {cleaned_text}, ")
        token_type_mask += [0] * len(prompt_tokens)    

        state_tokens = self._paligemma_tokenizer.encode(f"State: {state_str};\n", add_special_tokens=False)
        token_type_mask += [-2] * len(state_tokens)  # -2 for state tokens
        # bos添加起始标记,length: 128/133，随prompt长度变化，tokenize的结果是token id list
        prefix_tokens = prompt_tokens + state_tokens
        
        # tokenize action
        action_tokens = []
        if actions is not None:
            if type(self.fast_tokenizer_path) == str:
                # Tokenize actions with FAST tokenizer --> map to last tokens in PaliGemma vocab
                action_tokens = self._fast_tokenizer(actions[None])[0]
                action_tokens_in_pg = self._act_tokens_to_paligemma_tokens(action_tokens)

                # Convention: postfix contains 'Action:' followed by FAST tokens, followed by '|'
                # length: 72/94，随fast_tokenizer的输出长度变化
                action_tokens = (
                    self._paligemma_tokenizer.encode("Action: ", add_special_tokens=False)
                    + action_tokens_in_pg.tolist()
                )
            else:
                range_list = [(19, 29), (9, 19), (0, 9)]  # TODO: DEBUG 这里现在是写死的，后续要改
                tag_list = ["[right]", "[left]", "[toso]"]   # TODO: DEBUG 这里现在是写死的，后续要改
                for action_range, tag, func in zip(range_list, tag_list, self._fast_tokenizer):
                    t_action_tokens = func(actions[None, :, action_range[0]:action_range[1]])[0]
                    action_tokens_in_pg = self._act_tokens_to_paligemma_tokens(t_action_tokens).tolist()
                    action_tokens += action_tokens_in_pg + self._paligemma_tokenizer.encode(tag, add_special_tokens=False)
                
                action_tokens = (
                    self._paligemma_tokenizer.encode("Action: ", add_special_tokens=False)
                    + action_tokens
                )


        token_type_mask += [2] * len(action_tokens)
        
        # when bbox or action is not None, is training state, should add EOS_token
        eos_tokens = []
        if actions is not None:
            eos_tokens = [self._paligemma_tokenizer.eos_token_id]
        
        token_type_mask += [2] * len(eos_tokens)
        
        postfix_tokens = action_tokens + eos_tokens
        
        # Create output token sequence & masks
        # AR mask is 0 on prefix (bidirectional attention) and 1 on postfix (causal attention to all previous tokens)
        tokens = prefix_tokens + postfix_tokens
        token_mask = [True] * len(tokens)
        ar_mask = [0] * len(prefix_tokens) + [1] * len(postfix_tokens)
        loss_mask = [False] * len(prefix_tokens) + [True] * len(postfix_tokens)  # Loss on postfix only

        # Pad tokens to max length
        tokens_len = len(tokens)
        if tokens_len < self._max_len:
            padding = [False] * (self._max_len - tokens_len)
            tokens = tokens + padding
            token_mask = token_mask + padding
            ar_mask = ar_mask + padding
            loss_mask = loss_mask + padding
            token_type_mask += [3]*len(padding)
        else:
            if len(tokens) > self._max_len:
                logging.warning(
                    f"Token length ({len(tokens)}) exceeds max length ({self._max_len}), truncating. "
                    "Consider increasing the `max_token_len` in your model config if this happens frequently."
                )
            tokens = tokens[: self._max_len]
            token_mask = token_mask[: self._max_len]
            ar_mask = ar_mask[: self._max_len]
            loss_mask = loss_mask[: self._max_len]
            token_type_mask = token_type_mask[: self._max_len]
        return np.asarray(tokens), np.asarray(token_mask), np.asarray(ar_mask), np.asarray(loss_mask), np.asarray(token_type_mask)
    
    def extract_actions(self, tokens: np.ndarray, action_horizon: int, action_dim: int) -> np.ndarray:
        # Decode predicted output tokens
        decoded_tokens = self._paligemma_tokenizer.decode(tokens.tolist())

        # Extract actions from FAST model outputs
        if "Action: " not in decoded_tokens:
            return np.zeros((action_horizon, action_dim), dtype=np.float32)

        # Extract actions from decoded tokens
        raw_action_tokens = np.array(
            self._paligemma_tokenizer.encode(decoded_tokens.split("Action: ")[1].strip())
        )
        action_tokens = self._act_tokens_to_paligemma_tokens(raw_action_tokens)
        return self._fast_tokenizer.decode(
            [action_tokens.tolist()], time_horizon=action_horizon, action_dim=action_dim
        )[0]


    def extract_fast_actions(self, tokens: torch.Tensor, action_horizon: int, action_dim: int) -> torch.Tensor:
        """
        Extracts actions from predicted output tokens using the FAST model.

        Args:
            tokens (torch.Tensor): The input tensor of tokenized outputs.
            action_horizon (int): The number of timesteps for actions.
            action_dim (int): The dimensionality of each action.

        Returns:
            torch.Tensor: The extracted actions as a tensor of shape (action_horizon, action_dim).
        """
        if not isinstance(tokens, torch.Tensor):
            tokens = torch.tensor(tokens)
        # Decode predicted output tokens
        decoded_tokens = self._paligemma_tokenizer.batch_decode(tokens, skip_special_tokens=True)
        decoded_tokens = [''.join(decoded_tokens)]
        
        if type(self.fast_tokenizer_path) is str:
            cleaned_tokens = [
                tokens_sequence.split("Action: ")[1].strip().strip()
                for tokens_sequence in decoded_tokens
            ]
            raw_action_tokens = [
            self._paligemma_tokenizer.encode(sample_tokens, return_tensors="pt", padding=False)
            for sample_tokens in cleaned_tokens
            ]
            action_tokens_list = [
                self._act_tokens_to_paligemma_tokens(raw_action_token) for raw_action_token in raw_action_tokens
            ]
            # returns the tensor of decoded actions per sample in a list
            decoded_actions = [
                torch.tensor(data=self._fast_tokenizer.decode(
                    action_tokens.tolist(), time_horizon=action_horizon, action_dim=action_dim
                )[0], device=tokens.device)
                for action_tokens in action_tokens_list
            ]
        else:
            pattern = r"Action:(.*?)\[right\](.*?)\[left\](.*?)\[toso\]"
            cleaned_tokens = [
                re.search(pattern, tokens_sequence).groups()
                for tokens_sequence in decoded_tokens
            ]

            raw_action_tokens = []
            for token_list in cleaned_tokens:
                raw_action_tokens.append([self._paligemma_tokenizer.encode(sample_tokens.strip(), return_tensors="pt", padding=False) for sample_tokens in token_list])

            action_tokens_list = []
            for token_list in raw_action_tokens:
                action_tokens_list.append([self._act_tokens_to_paligemma_tokens(tokens=raw_action_token) for raw_action_token in token_list])

            decoded_actions = []
            action_dim_list = [10, 10, 9]  # TODO: 这里目前是按照right、left和toso写死的
            for token_list in action_tokens_list:
                _actions = torch.cat([
                    torch.tensor(data=self._fast_tokenizer[idx].decode(  # 注意这里是按照顺序获取tokenizer
                        token_list[idx].tolist(), time_horizon=action_horizon, action_dim=action_dim_list[idx]
                    )[0], device=tokens.device)
                    for idx in range(2, -1, -1)  # 直接反向，顺序 toso left right
                ], dim = -1)
                _actions = torch.cat([_actions, torch.zeros([_actions.shape[0], action_dim - _actions.shape[1]], device=tokens.device)], dim=-1)
                decoded_actions.append(_actions)

        return torch.stack(
            decoded_actions,
            dim=0,
        )

class DualSystemProcessor(ProcessorMixin):
    attributes = ["tokenizer"]
    tokenizer_class = "GemmaTokenizer"

    def __init__(
        self,
        max_len = 200,
        tokenizer=None,
        fast_tokenizer_path="/perception/liyifan/local_tokenizer",
        **kwargs):
        self.max_len = max_len
        if tokenizer is None:
            self.tokenizer = GemmaTokenizer.from_pretrained(
                "google/paligemma-3b-pt-224",
                local_files_only=True,
            )
        else:
            self.tokenizer = tokenizer
        
        self.tokenizer_ = Pi05Tokenizer(max_len=max_len, fast_tokenizer_path=fast_tokenizer_path)
        super().__init__(self.tokenizer, **kwargs)
        
    @classmethod
    def register_auto(cls):
        cls.register_for_auto_class("AutoProcessor")

    def apply_augmentations(self, images, train=True):
        out_images = {}
        for key in images:
            image = images[key]
            image = torch.from_numpy(np.array(image))

            # TODO: This is a hack to handle both [B, C, H, W] and [B, H, W, C] formats
            # Handle both [B, C, H, W] and [B, H, W, C] formats
            is_channels_first = image.shape[1] == 3  # Check if channels are in dimension 1

            if is_channels_first:
                # Convert [B, C, H, W] to [B, H, W, C] for processing
                image = image.permute(0, 2, 3, 1)
            
            if train:
                # Convert from [-1, 1] to [0, 1] for PyTorch augmentations
                image = image / 2.0 + 0.5

                # Apply PyTorch-based augmentations
                if "wrist" not in key:
                    # Geometric augmentations for non-wrist cameras
                    height, width = image.shape[1:3]

                    # Random crop and resize
                    crop_height = int(height * 0.95)
                    crop_width = int(width * 0.95)

                    # Random crop
                    max_h = height - crop_height
                    max_w = width - crop_width
                    if max_h > 0 and max_w > 0:
                        # Use tensor operations instead of .item() for torch.compile compatibility
                        start_h = torch.randint(0, max_h + 1, (1,), device=image.device)
                        start_w = torch.randint(0, max_w + 1, (1,), device=image.device)
                        image = image[:, start_h : start_h + crop_height, start_w : start_w + crop_width, :]

                    # Resize back to original size
                    image = torch.nn.functional.interpolate(
                        image.permute(0, 3, 1, 2),  # [b, h, w, c] -> [b, c, h, w]
                        size=(height, width),
                        mode="bilinear",
                        align_corners=False,
                    ).permute(0, 2, 3, 1)  # [b, c, h, w] -> [b, h, w, c]
                    # Random rotation (small angles)
                    # Use tensor operations instead of .item() for torch.compile compatibility
                    angle = torch.rand(1, device=image.device) * 10 - 5  # Random angle between -5 and 5 degrees
                    if torch.abs(angle) > 0.1:  # Only rotate if angle is significant
                        # Convert to radians
                        angle_rad = angle * torch.pi / 180.0

                        # Create rotation matrix
                        cos_a = torch.cos(angle_rad)
                        sin_a = torch.sin(angle_rad)

                        # Apply rotation using grid_sample
                        grid_x = torch.linspace(-1, 1, width, device=image.device)
                        grid_y = torch.linspace(-1, 1, height, device=image.device)

                        # Create meshgrid
                        grid_y, grid_x = torch.meshgrid(grid_y, grid_x, indexing="ij")

                        # Expand to batch dimension
                        grid_x = grid_x.unsqueeze(0).expand(image.shape[0], -1, -1)
                        grid_y = grid_y.unsqueeze(0).expand(image.shape[0], -1, -1)

                        # Apply rotation transformation
                        grid_x_rot = grid_x * cos_a - grid_y * sin_a
                        grid_y_rot = grid_x * sin_a + grid_y * cos_a

                        # Stack and reshape for grid_sample
                        grid = torch.stack([grid_x_rot, grid_y_rot], dim=-1)

                        image = torch.nn.functional.grid_sample(
                            image.permute(0, 3, 1, 2),  # [b, h, w, c] -> [b, c, h, w]
                            grid,
                            mode="bilinear",
                            padding_mode="zeros",
                            align_corners=False,
                        ).permute(0, 2, 3, 1)  # [b, c, h, w] -> [b, h, w, c]

                # Color augmentations for all cameras
                # Random brightness
                # Use tensor operations instead of .item() for torch.compile compatibility
                brightness_factor = 0.7 + torch.rand(1, device=image.device) * 0.6  # Random factor between 0.7 and 1.3
                image = image * brightness_factor

                # Random contrast
                # Use tensor operations instead of .item() for torch.compile compatibility
                contrast_factor = 0.6 + torch.rand(1, device=image.device) * 0.8  # Random factor between 0.6 and 1.4
                mean = image.mean(dim=[1, 2, 3], keepdim=True)
                image = (image - mean) * contrast_factor + mean

                # Random saturation (convert to HSV, modify S, convert back)
                # For simplicity, we'll just apply a random scaling to the color channels
                # Use tensor operations instead of .item() for torch.compile compatibility
                saturation_factor = 0.5 + torch.rand(1, device=image.device) * 1.0  # Random factor between 0.5 and 1.5
                gray = image.mean(dim=-1, keepdim=True)
                image = gray + (image - gray) * saturation_factor

                # Clamp values to [0, 1]
                image = torch.clamp(image, 0, 1)

                # Back to [-1, 1]
                image = image * 2.0 - 1.0

            # Convert back to [B, C, H, W] format if it was originally channels-first
            if is_channels_first:
                image = image.permute(0, 3, 1, 2)  # [B, H, W, C] -> [B, C, H, W]

            out_images[key] = image
        return out_images

    def __call__(self, examples: Sequence[Dict]) -> BatchFeature:
        train = "actions" in examples[0]
        processed = {}
        images, images_for_fast = {}, {}
        image_masks, image_masks_for_fast =  {}, {}
        states, states_for_fast, delta_states = [], [], []
        actions, actions_for_fast = [], []
        tokenized_prompts, tokenized_prompt_masks, token_ar_masks, token_loss_masks, token_type_masks = [], [], [], [], []

        for example in examples:
            for key, value in example["images"].items():
                images.setdefault(key, []).append(value)
                images_for_fast.setdefault(key, []).append(example["images_for_fast"][key])
                image_masks.setdefault(key, []).append(example["image_masks"][key])
                image_masks_for_fast.setdefault(key, []).append(example["image_masks_for_fast"][key])
    
            if train:
                tokenized_prompt, tokenized_prompt_mask, token_ar_mask, token_loss_mask, token_type_mask = self.tokenizer_.tokenize(example["prompt"], example["state"], example["actions"])
                actions.append(np.asarray(example["actions"]))
                actions_for_fast.append(np.asarray(example["actions_for_fast"]))
            else:
                tokenized_prompt, tokenized_prompt_mask, token_ar_mask, token_loss_mask, token_type_mask = self.tokenizer_.tokenize(example["prompt"], example["state"], None)
            
            if "delta_state" in example:
                delta_states.append(np.asarray(example["delta_state"]))

            states.append(np.asarray(example["state"]))
            states_for_fast.append(np.asarray(example["state_for_fast"]))
            tokenized_prompts.append(tokenized_prompt)
            tokenized_prompt_masks.append(tokenized_prompt_mask)
            token_ar_masks.append(token_ar_mask)
            token_loss_masks.append(token_loss_mask)
            token_type_masks.append(token_type_mask)
        
        for key in image_masks:
            image_masks[key] = torch.from_numpy(np.array(image_masks[key]))
        for key in image_masks_for_fast:
            image_masks_for_fast[key] = torch.from_numpy(np.array(image_masks_for_fast[key]))

        processed["state"] = torch.from_numpy(np.stack(states, axis=0))
        processed["state_for_fast"] = torch.from_numpy(np.stack(states_for_fast, axis=0))
        processed["tokenized_prompt"] = torch.from_numpy(np.stack(tokenized_prompts, axis=0))
        processed["tokenized_prompt_mask"] = torch.from_numpy(np.stack(tokenized_prompt_masks, axis=0).astype(np.bool_))
        processed["token_ar_masks"] = torch.from_numpy(np.stack(token_ar_masks, axis=0).astype(np.bool_))
        processed["token_loss_masks"] = torch.from_numpy(np.stack(token_loss_masks, axis=0).astype(np.bool_))
        processed["token_type_masks"] = torch.from_numpy(np.stack(token_type_masks, axis=0).astype(np.bool_))
        processed["images"] = self.apply_augmentations(images, train)
        processed["images_for_fast"] = self.apply_augmentations(images_for_fast, train)
        processed["image_masks"] = image_masks
        processed["image_masks_for_fast"] = image_masks_for_fast
        
        if "delta_state" in examples[0]:
            processed["delta_state"] = torch.from_numpy(np.stack(delta_states, axis=0))

        if train:
            processed["actions"] = torch.from_numpy(np.stack(actions, axis=0))
            processed["actions_for_fast"] = torch.from_numpy(np.stack(actions_for_fast, axis=0))

        return BatchFeature(data={**processed})
            