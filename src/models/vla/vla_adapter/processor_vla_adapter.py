import math
import numpy as np
from typing import Any, ClassVar, List, Optional, Dict, Union, Sequence, Tuple, Callable
import random
import timm.data
from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor
import torchvision.transforms.functional as TVF
from transformers import ProcessorMixin, BatchFeature, PreTrainedTokenizerBase, ImageProcessingMixin, Qwen2Tokenizer
from PIL import Image
import torch
from torch import Tensor
from transformers.utils import TensorType
from transformers.models.qwen2.tokenization_qwen2_fast import Qwen2TokenizerFast
from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Literal

from src.trainer.vla_trainer import register_processor
from src.utils.BaseProcessor import (
    BaseProcessor,
    _DEFAULT_IMAGE_AUGMENTATION,
    _DEFAULT_KEY_MAPPING,
    _DEFAULT_VALID_ACTION,
)

IGNORE_INDEX = -100
NUM_TOKENS = 64
ACTION_TOKEN_BEGIN_IDX = 151386
STOP_INDEX = 2  # '</s>'
# === Prompt Builder ===
SYS_PROMPTS = {
    "prismatic": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
    "openvla": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
}

class PromptBuilder(ABC):
    def __init__(self, model_family: str, system_prompt: Optional[str] = None) -> None:

        # Only some models define a system prompt => let subclasses handle this logic!
        self.system_prompt = system_prompt

    @abstractmethod
    def add_turn(self, role: str, message: str) -> str: ...

    @abstractmethod
    def get_potential_prompt(self, user_msg: str) -> None: ...

    @abstractmethod
    def get_prompt(self) -> str: ...


class PurePromptBuilder(PromptBuilder):
    def __init__(self, model_family: str, system_prompt: Optional[str] = None) -> None:
        super().__init__(model_family, system_prompt)

        # TODO (siddk) =>> Can't always assume LlamaTokenizer --> FIX ME!
        self.bos, self.eos = "<s>", "</s>"

        # Get role-specific "wrap" functions
        self.wrap_human = lambda msg: f"In: {msg}\nOut: "
        self.wrap_gpt = lambda msg: f"{msg if msg != '' else ' '}{self.eos}"

        # === `self.prompt` gets built up over multiple turns ===
        self.prompt, self.turn_count = "", 0

    def add_turn(self, role: str, message: str) -> str:
        assert (role == "human") if (self.turn_count % 2 == 0) else (role == "gpt")
        message = message.replace("<image>", "").strip()

        if (self.turn_count % 2) == 0:
            human_message = self.wrap_human(message)
            wrapped_message = human_message
        else:
            gpt_message = self.wrap_gpt(message)
            wrapped_message = gpt_message

        # Update Prompt
        self.prompt += wrapped_message

        # Bump Turn Counter
        self.turn_count += 1

        # Return "wrapped_message" (effective string added to context)
        return wrapped_message

    def get_potential_prompt(self, message: str) -> None:
        # Assumes that it's always the user's (human's) turn!
        prompt_copy = str(self.prompt)

        human_message = self.wrap_human(message)
        prompt_copy += human_message

        return prompt_copy.removeprefix(self.bos).rstrip()

    def get_prompt(self) -> str:
        # Remove prefix <bos> (if exists) because it gets auto-inserted by tokenizer!
        return self.prompt.removeprefix(self.bos).rstrip()

class QwenPromptBuilder(PromptBuilder):
    def __init__(self, model_family: str, system_prompt: Optional[str] = None) -> None:
        super().__init__(model_family, system_prompt)

        self.system_prompt = (SYS_PROMPTS[model_family] if system_prompt is None else self.system_prompt).strip()

        # Note =>> Qwen Tokenizer is an instance of `Qwen2Tokenizer(Fast)`
        #      =>> By default, there is *no* <BOS> token. we add <EOS> manually.
        self.bos = self.start = "<|im_start|>"  # NOTE this is not used
        self.eos = "<|endoftext|>"

        self.end = "<|im_end|>"

        # Get role-specific "wrap" functions
        #   =>> Note that placement of <bos>/<eos> were based on experiments generating from Phi-2 in Input/Output mode
        self.wrap_system = lambda msg: f"{self.start}system\n{msg}{self.end}\n"
        self.wrap_human = lambda msg: f"{self.start}user\n{msg}{self.end}\n{self.start}assistant\n"
        self.wrap_gpt = lambda msg: f"{msg if msg != '' else ' '}{self.end}\n"

        # === `self.prompt` gets built up over multiple turns ===
        self.prompt, self.turn_count = "", 0

    def add_turn(self, role: str, message: str) -> str:
        assert (role == "human") if (self.turn_count % 2 == 0) else (role == "gpt")
        message = message.replace("<image>", "").strip()

        # Special Handling for "first" input --> add an optional system prompt to the beginning.
        if self.turn_count == 0 and self.system_prompt is not None:
            self.prompt += self.wrap_system(self.system_prompt)

        if (self.turn_count % 2) == 0:
            human_message = self.wrap_human(message)
            wrapped_message = human_message
        else:
            gpt_message = self.wrap_gpt(message)
            wrapped_message = gpt_message

        # Update Prompt
        self.prompt += wrapped_message

        # Bump Turn Counter
        self.turn_count += 1

        # Return "wrapped_message" (effective string added to context)
        return wrapped_message

    def get_potential_prompt(self, message: str) -> None:
        # Assumes that it's always the user's (human's) turn!
        prompt_copy = str(self.prompt)

        human_message = self.wrap_human(message)
        prompt_copy += human_message

        return prompt_copy

    def get_prompt(self) -> str:
        # add EOS if we ended on a "gpt" role (turns is a multiple of 2)
        if self.turn_count % 2 == 0:
            # remove the newline before EOS
            assert self.prompt[-1] == "\n", f"malformed prompt ({self.prompt}) missing newline before EOS append!"
            return self.prompt[:-1] + self.eos

        return self.prompt

# === Action Tokenizer ===
class ActionTokenizer:
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        bins: int = 256,
        min_action: int = -1,
        max_action: int = 1,
        use_extra: bool = False,
    ) -> None:
        """
        Discretizes continuous robot actions into N bins per dimension and maps to the least used tokens.

        NOTE =>> by default, assumes a BPE-style tokenizer akin to the LlamaTokenizer, where *the least used tokens*
                 appear at the end of the vocabulary!

        :param tokenizer: Base LLM/VLM tokenizer to extend.
        :param bins: Number of bins for each continuous value; we'll adopt a uniform binning strategy.
        :param min_action: Minimum action value (for clipping, setting lower bound on bin interval).
        :param max_action: Maximum action value (for clipping, setting upper bound on bin interval).
        :param use_extra: Use the extra tokens (not just the last ones), only implemented for Qwen2
        """
        self.tokenizer, self.n_bins, self.min_action, self.max_action = tokenizer, bins, min_action, max_action

        # Create Uniform Bins + Compute Bin Centers
        self.bins = np.linspace(min_action, max_action, self.n_bins)
        self.bin_centers = (self.bins[:-1] + self.bins[1:]) / 2.0

        self.tokenizer_len = self.tokenizer.vocab_size
        if isinstance(tokenizer, Qwen2TokenizerFast) and use_extra:
            self.tokenizer_len = len(self.tokenizer)
        elif use_extra:
            raise NotImplementedError("Cannot use extra tokens for this tokenizer!")

        # [Contract] Set "action_token_begin_idx" based on `self.tokenizer.vocab_size - (self.n_bins + 1)`
        #   =>> Assumes we're always overwriting the final `n_bins` tokens of the vocabulary!
        self.action_token_begin_idx: int = int(self.tokenizer_len - (self.n_bins + 1))
        self.action_token_end_idx: int = int(self.tokenizer_len)

    def __call__(self, action: np.ndarray, use_minivlm) -> Union[str, List[str]]:
        """Clip & bin actions to *the last `n_bins` tokens* of the vocabulary (e.g., tokenizer.vocab[-256:])."""
        action = np.clip(action, a_min=float(self.min_action), a_max=float(self.max_action))
        discretized_action = np.digitize(action, self.bins)

        # import pdb; pdb.set_trace()
        if use_minivlm:
            return (self.tokenizer_len - discretized_action).tolist()

        else:
            # Handle single element vs. batch
            if len(discretized_action.shape) <= 1:
                return self.tokenizer.decode(list(self.tokenizer_len - discretized_action))
            else:
                return self.tokenizer.batch_decode((self.tokenizer_len - discretized_action).tolist())

    def decode_token_ids_to_actions(self, action_token_ids: np.ndarray) -> np.ndarray:
        """
        Returns continuous actions for discrete action token IDs.

        NOTE =>> Because of the way the actions are discretized w.r.t. the bins (and not the bin centers), the
                 digitization returns bin indices between [1, # bins], inclusive, when there are actually only
                 (# bins - 1) bin intervals.

                 Therefore, if the digitization returns the last possible index, we map this to the last bin interval.

        EXAMPLE =>> Let's say self._bins has 256 values. Then self._bin_centers has 255 values. Digitization returns
                    indices between [1, 256]. We subtract 1 from all indices so that they are between [0, 255]. There
                    is still one index (i==255) that would cause an out-of-bounds error if used to index into
                    self._bin_centers. Therefore, if i==255, we subtract 1 from it so that it just becomes the index of
                    the last bin center. We implement this simply via clipping between [0, 255 - 1].
        """
        discretized_actions = self.tokenizer_len - action_token_ids
        discretized_actions = np.clip(discretized_actions - 1, a_min=0, a_max=self.bin_centers.shape[0] - 1)

        return self.bin_centers[discretized_actions]

    @property
    def vocab_size(self) -> int:
        return self.n_bins

    @property
    def required_future_horizon(self) -> int:
        # the number of future action horizon elements
        return 0

# === Image Processing ===
def letterbox_pad_transform(image: Image.Image, padding_fill_value: Tuple[int, int, int]) -> Image.Image:
    """Given a PIL.Image, pad to square by adding a symmetric border around the height/width."""
    (w, h), max_wh = image.size, max(image.size)
    horizontal_pad, vertical_pad = int((max_wh - w) / 2), int((max_wh - h) / 2)
    padding = (horizontal_pad, vertical_pad, horizontal_pad, vertical_pad)

    return TVF.pad(image, padding, fill=padding_fill_value, padding_mode="constant")

class PrismaticImageProcessor(ImageProcessingMixin):
    model_input_names: ClassVar[List[str]] = ["pixel_values"]

    def __init__(
        self,
        use_fused_vision_backbone: bool = False,
        image_resize_strategy: str = "letterbox",
        input_sizes: Optional[List[Tuple[int, int, int]]] = None,
        interpolations: Optional[List[str]] = None,
        means: Optional[List[Tuple[float, float, float]]] = None,
        stds: Optional[List[Tuple[float, float, float]]] = None,
        **kwargs: str,
    ) -> None:
        """
        Initialize a PrismaticImageProcessor as a wrapper around a torchvision transform; this transform will be
        created by TIMM, and edited to follow our custom `image_resize_strategy` logic.

        @param use_fused_vision_backbone: Boolean indicating single or fused (dual) vision backbone
        @param image_resize_strategy: Prismatic image resize strategy in < resize-naive | resize-crop | letterbox >
        @param input_size: [TIMM :: `data_cfg`] Input image size as tuple (channels, width, height)
        @param interpolation: [TIMM :: `data_cfg`] Interpolation as string (default: "bicubic")
        @param mean: [TIMM :: `data_cfg`] Normalization mean as float tuple (or two-tuple if `fused_backbone`)
        @param std: [TIMM :: `data_cfg`] Normalization std as float tuple (or two-tuple if `fused_backbone`)
        """
        self.use_fused_vision_backbone = use_fused_vision_backbone
        self.image_resize_strategy = image_resize_strategy

        # Handle `None` default values
        input_sizes = [(3, 224, 224)] if input_sizes is None else input_sizes
        means = [(0.5, 0.5, 0.5)] if means is None else means
        stds = [(0.5, 0.5, 0.5)] if stds is None else stds

        # TIMM `data_cfg` Parameters
        self.input_sizes, self.interpolations, self.means, self.stds = input_sizes, interpolations, means, stds

        # Grab torchvision transforms via TIMM =>> need to parse for specific "functional" transform values!
        self.tvf_resize_params, self.tvf_crop_params, self.tvf_normalize_params = [], [], []
        self.tvf_do_letterbox, self.tvf_letterbox_fill = False, None

        self.image_augment_kwargs = {
            "random_resized_crop": {"scale": (0.9, 0.9), "ratio": (1.0, 1.0)},
            "random_brightness": (0.2,),
            "random_contrast": (0.8, 1.2),
            "random_saturation": (0.8, 1.2),
            "random_hue": (0.05,),
            "augment_order": [
                "random_resized_crop",
                "random_brightness",
                "random_contrast",
                "random_saturation",
                "random_hue",
            ],
        }

        for idx in range(len(input_sizes)):
            transform = timm.data.create_transform(
                input_size=self.input_sizes[idx],
                interpolation=self.interpolations[idx],
                mean=self.means[idx],
                std=self.stds[idx],
                crop_pct=1.0,  # Set to 1.0 to ignore cropping (initial Resize sets `input_size`)
                crop_mode="center",  # Default crop mode -- no-op when `crop_pct == 1.0`
                is_training=False,  # No image augmentations when loading the transform!
            )

            # [Validation] Ensure appropriate transform structure, expected sizes
            if not (
                isinstance(transform, Compose)
                and (len(transform.transforms) == 4)
                and isinstance(transform.transforms[0], Resize)
                and isinstance(transform.transforms[1], CenterCrop)
                and isinstance(transform.transforms[2], ToTensor)
                and isinstance(transform.transforms[3], Normalize)
                and (transform.transforms[0].size == self.input_sizes[idx][-1])
                and (transform.transforms[1].size == self.input_sizes[idx][-2:])
            ):
                raise ValueError(f"Unexpected TIMM image transformation structure/sizes: `{transform}`")

            # HF Image Processors *must* be JSON-serializable; as such, cannot have torchvision. as an attribute.
            #   => Instead, we're going to parse the transform and call "torchvision.transforms.functional" (`tvf`)
            resize_t, crop_t, norm_t = transform.transforms[0], transform.transforms[1], transform.transforms[3]
            self.tvf_resize_params.append(
                {
                    "size": resize_t.size,
                    "interpolation": TVF.pil_modes_mapping[resize_t.interpolation],
                    "max_size": None,
                    "antialias": True,
                }
            )
            self.tvf_crop_params.append({"output_size": crop_t.size})
            self.tvf_normalize_params.append(
                {
                    "mean": norm_t.mean.float().numpy().tolist(),
                    "std": norm_t.std.float().numpy().tolist(),
                    "inplace": False,
                }
            )
            self.tvf_do_letterbox, self.tvf_letterbox_fill = False, None

            # Handle Prismatic `image_resize_strategy`
            if self.image_resize_strategy == "resize-naive":
                self.tvf_resize_params[idx]["size"] = (resize_t.size, resize_t.size)
            elif self.image_resize_strategy == "letterbox":
                self.tvf_do_letterbox, self.tvf_letterbox_fill = True, tuple([int(x * 255) for x in self.means[idx]])
            elif self.image_resize_strategy == "resize-crop":
                pass
            else:
                raise ValueError(f"Image resize strategy `{self.image_resize_strategy}` is not supported!")

        # Dispatch **kwargs to super()
        super().__init__(**kwargs)

    def apply_augmentations(self, image: Image.Image, train: bool = False) -> Image.Image:
        if not train:
            return image

        aug_cfg = self.image_augment_kwargs
        width, height = image.size

        for aug in aug_cfg.get("augment_order", []):
            if aug == "random_resized_crop" and "random_resized_crop" in aug_cfg:
                crop_cfg = aug_cfg["random_resized_crop"]
                scale_min, scale_max = crop_cfg.get("scale", (1.0, 1.0))
                ratio_min, ratio_max = crop_cfg.get("ratio", (1.0, 1.0))

                scale = scale_min if scale_min == scale_max else random.uniform(scale_min, scale_max)
                if ratio_min == ratio_max:
                    ratio = ratio_min
                else:
                    ratio = math.exp(random.uniform(math.log(ratio_min), math.log(ratio_max)))

                target_area = scale * width * height
                crop_w = int(round(math.sqrt(target_area * ratio)))
                crop_h = int(round(math.sqrt(target_area / ratio)))

                crop_w = min(crop_w, width)
                crop_h = min(crop_h, height)

                if crop_w == width and crop_h == height:
                    left = 0
                    top = 0
                else:
                    left = random.randint(0, width - crop_w)
                    top = random.randint(0, height - crop_h)

                image = TVF.resized_crop(
                    image,
                    top,
                    left,
                    crop_h,
                    crop_w,
                    size=(height, width),
                    interpolation=TVF.InterpolationMode.BICUBIC,
                )

            elif aug == "random_brightness" and "random_brightness" in aug_cfg:
                (delta,) = aug_cfg["random_brightness"]
                factor = 1.0 + random.uniform(-delta, delta)
                image = TVF.adjust_brightness(image, factor)

            elif aug == "random_contrast" and "random_contrast" in aug_cfg:
                low, high = aug_cfg["random_contrast"]
                factor = random.uniform(low, high)
                image = TVF.adjust_contrast(image, factor)

            elif aug == "random_saturation" and "random_saturation" in aug_cfg:
                low, high = aug_cfg["random_saturation"]
                factor = random.uniform(low, high)
                image = TVF.adjust_saturation(image, factor)

            elif aug == "random_hue" and "random_hue" in aug_cfg:
                (max_delta,) = aug_cfg["random_hue"]
                hue_factor = random.uniform(-max_delta, max_delta)
                image = TVF.adjust_hue(image, hue_factor)

        return image

    def apply_transform(self, img: Image.Image, train: bool = False) -> torch.Tensor:
        """Apply `functional` variant of TIMM's Transform = Compose([Resize -> CenterCrop -> ToTensor -> Normalize])"""
        img = self.apply_augmentations(img, train=train)
        if self.tvf_do_letterbox:
            img = letterbox_pad_transform(img, self.tvf_letterbox_fill)

        # [Contract] Fused Backbones expect "channel-stacked" inputs; we'll unpack on the model side!
        imgs_t = []
        for idx in range(len(self.input_sizes)):
            img_idx = TVF.resize(img, **self.tvf_resize_params[idx])
            img_idx = TVF.center_crop(img_idx, **self.tvf_crop_params[idx])
            img_idx_t = TVF.to_tensor(img_idx)
            img_idx_t = TVF.normalize(img_idx_t, **self.tvf_normalize_params[idx])
            imgs_t.append(img_idx_t)

        # [Contract] `imgs_t` is a list of Tensors of shape [3, input_size, input_size]; stack along dim = 0
        img_t = torch.vstack(imgs_t)

        return img_t

    def preprocess(
        self,
        images: Union[Image.Image, List[Image.Image]],
        return_tensors: Optional[Union[str, TensorType]] = None,
        **_: str,
    ) -> BatchFeature:
        """
        Preprocess an image (or batch of images); note that unlike the `transformers :: BaseImageProcessor` we
        explicitly only handle PIL.Image.Image instances for simplicity.

        @param images: A (batch of) PIL.Image.Image instance(s) to preprocess.
        @param return_tensors: BatchFeature default Tensor format (e.g., "pt" for torch); if None, returns np.ndarray

        @return: Instance of `transformers :: BatchFeature` with a single key "pixel_values"
        """
        if not isinstance(images, list):
            images = [images]

        # Apply `self.img_transform` to each image (will return list of torch.Tensors); stack into "batched" Tensor
        pixel_values = torch.stack([self.apply_transform(img.convert("RGB")) for img in images])

        # Return BatchFeature =>> note that for compatibility, constructor expects Dict[str, np.ndarray], so we convert
        return BatchFeature(data={"pixel_values": pixel_values.float().numpy()}, tensor_type=return_tensors)

    def __call__(self, images: Union[Image.Image, List[Image.Image]], **kwargs) -> BatchFeature:
        return self.preprocess(images, **kwargs)

@register_processor("vla_adapter")
class VlaAdapterProcessor(ProcessorMixin, BaseProcessor):
    """Processor for VLA Adapter model with ActionTokenizer support."""
    attributes: ClassVar[List[str]] = ["tokenizer"]
    tokenizer_class: str = "AutoTokenizer"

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
        tokenizer: Optional[PreTrainedTokenizerBase] = None,
        phase: Literal["train", "eval"] = "train",
        # VLA Adapter specific parameters
        use_minivlm: bool = True,
        predict_stop_token: bool = True,
        action_bins: int = 256,
        min_action: int = -1,
        max_action: int = 1,
        use_extra_tokens: bool = False,
        use_fused_vision_backbone: bool = True,
        image_resize_strategy: str = "resize-naive",
        vision_input_sizes: Optional[List[Tuple[int, int, int]]] = None,
        vision_interpolations: Optional[List[str]] = None,
        vision_means: Optional[List[Tuple[float, float, float]]] = None,
        vision_stds: Optional[List[Tuple[float, float, float]]] = None,
        **kwargs
    ):
        self.phase = phase
        self.key_mapping = key_mapping if key_mapping is not None else _DEFAULT_KEY_MAPPING

        # Image processing
        self.image_resolution = image_resolution
        self.image_augmentation = image_augmentation

        # Action mode processing
        self.max_action_dim = max_action_dim
        self.valid_action = valid_action
        self.valid_action_dim = sum(max(0, end - start) for start, end in self.valid_action.values())
        self.action_mode = action_mode
        self.delta_action_mask = tuple(delta_action_mask) if delta_action_mask is not None else None
        self.state_axis = state_axis
        self.action_axis = action_axis
        self._last_instances: Sequence[Dict] | None = None
        self._last_state_batch: np.ndarray | None = None

        # Normalization processing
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
            self._shared_stats = self.normalization_stats.get("share_norm") if share_normalization_stats else None

        # Language tokenizer
        if tokenizer is None:
            tokenizer = Qwen2Tokenizer.from_pretrained(
                "Qwen/Qwen2.5-0.5B",
                local_files_only=False,  # Allow downloading if not available locally
            )

        # VLA Adapter specific: ActionTokenizer
        self.action_tokenizer = ActionTokenizer(
            tokenizer,
            bins=action_bins,
            min_action=min_action,
            max_action=max_action,
            use_extra=use_extra_tokens,
        )
        self.use_minivlm = use_minivlm
        self.predict_stop_token = predict_stop_token

        # Vision-specific image processor (for pixel_values)
        self.vision_image_processor = PrismaticImageProcessor(
            use_fused_vision_backbone=use_fused_vision_backbone,
            image_resize_strategy=image_resize_strategy,
            input_sizes=vision_input_sizes or [[3, 224, 224], [3, 224, 224]],
            interpolations=vision_interpolations or ["bicubic", "bicubic"],
            means=vision_means or [[0.485, 0.456, 0.406], [0.485, 0.456, 0.406]],
            stds=vision_stds or [[0.229, 0.224, 0.225], [0.5, 0.5, 0.5]],
        )

        # Initialize parent ProcessorMixin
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
        state_action_transform = self.create_state_action_select_and_pad_transform(
            key_mapping=self.key_mapping,
            valid_action=self.valid_action,
            max_action_dim=self.max_action_dim,
        )

        # Create action mode transform (delta/absolute conversion)
        action_mode_transform = self.create_action_mode_transform(
            state_key=self.key_mapping["state"],
            actions_key=self.key_mapping["actions"],
            action_mode=self.action_mode,
            delta_action_mask=self.delta_action_mask,
            state_axis=self.state_axis,
            action_axis=self.action_axis,
            valid_action=self.valid_action,
        )

        # Compose all transforms
        transforms = [
            image_transform,
            state_action_transform,
            action_mode_transform,
        ]
        return self.compose_transforms(transforms)

    @classmethod
    def register_auto(cls):
        cls.register_for_auto_class("AutoProcessor")

    # NOTE: for JIT-compatibility, we need to be more restrictive here and use specific types instead of Iterable.
    def pad_sequence(
        self,
        sequences: Union[Tensor, list[Tensor]],
        batch_first: bool = False,
        padding_value: float = 0.0,
        padding_side: str = "right",
    ) -> Tensor:
        r"""Pad a list of variable length Tensors with :attr:`padding_value`.

        ``pad_sequence`` stacks a list of Tensors along a new dimension, and pads them
        to equal length. :attr:`sequences` can be list of sequences with size ``L x *``,
        where `L` is length of the sequence and ``*`` is any number of dimensions
        (including ``0``). If :attr:`batch_first` is ``False``, the output is of size
        ``T x B x *``, and ``B x T x *`` otherwise, where ``B`` is the batch size
        (the number of elements in :attr:`sequences`), ``T`` is the length of the longest
        sequence.

        Example:
            >>> from torch.nn.utils.rnn import pad_sequence
            >>> a = torch.ones(25, 300)
            >>> b = torch.ones(22, 300)
            >>> c = torch.ones(15, 300)
            >>> pad_sequence([a, b, c]).size()
            torch.Size([25, 3, 300])

        Note:
            This function returns a Tensor of size ``T x B x *`` or ``B x T x *``
            where `T` is the length of the longest sequence. This function assumes
            trailing dimensions and type of all the Tensors in sequences are same.

        Args:
            sequences (list[Tensor]): list of variable length sequences.
            batch_first (bool, optional): if ``True``, the output will be in ``B x T x *``
                format, ``T x B x *`` otherwise.
            padding_value (float, optional): value for padded elements. Default: ``0``.
            padding_side (str, optional): the side to pad the sequences on.
                Default: ``'right'``.

        Returns:
            Tensor of size ``T x B x *`` if :attr:`batch_first` is ``False``.
            Tensor of size ``B x T x *`` otherwise
        """
        if not (torch.jit.is_tracing() or torch.jit.is_scripting()):
            # JIT doesn't support `Iterable`
            if not isinstance(sequences, Iterable):
                msg = (
                    "pad_sequence: Expected iterable for input sequences, but got arg of type: "
                    f"{type(sequences)}"
                )
                raise RuntimeError(msg)

            # In JIT context this leads to,
            # RuntimeError: cannot statically infer the expected size of a list in this context
            sequences = tuple(sequences)  # type: ignore[assignment]
        else:
            # For JIT, we only support Union[Tensor, Tuple[Tensor]]
            if isinstance(sequences, torch.Tensor):
                sequences = sequences.unbind(0)  # type: ignore[assignment]

        # assuming trailing dimensions and type of all the Tensors
        # in sequences are same and fetching those from sequences[0]
        return torch._C._nn.pad_sequence(
            sequences,  # type: ignore[arg-type]
            batch_first,
            padding_value,
            padding_side,  # type: ignore[arg-type]
        )

    def __call__(self, instances: Sequence[Dict]) -> BatchFeature:
        """
        Process instances with full data pipeline:
        1. State/action selection, delta transform, and normalization
        2. Image processing with vision_image_processor (for pixel_values)
        3. Action tokenization
        4. Text tokenization with ActionTokenizer
        """
        processed = {}

        # ==== Step 1: Process state and actions using BaseProcessor logic ====
        state_key = self.key_mapping["state"]
        actions_key = self.key_mapping["actions"]
        images_key = dict(self.key_mapping["images"])
        reverse_images_key = {v: k for k, v in images_key.items()}
        prompt_key = self.key_mapping["prompt"]

        # State and actions are already processed in per-sample transform
        # (selection, padding, and action mode transformation are done)
        state_batch = torch.stack([instance[state_key] for instance in instances], dim=0)

        if self.phase == "train":
            actions_batch = torch.stack([instance[actions_key] for instance in instances], dim=0)
        elif self.phase == "eval":
            if not self.share_normalization_stats:
                self._last_instances = instances
            self._last_state_batch = state_batch.cpu().numpy()

        # Normalize state and actions
        normalized_state_batch = self._normalize_field_batch(
            state_batch.cpu().numpy(),
            "state",
            instances,
            stats_map=self.normalization_stats,
            shared_stats=self._shared_stats,
            mode=self.normalization_mode,
        )

        if self.phase == "train":
            normalized_actions_batch = self._normalize_field_batch(
                actions_batch.cpu().numpy(),
                "actions",
                instances,
                stats_map=self.normalization_stats,
                shared_stats=self._shared_stats,
                mode=self.normalization_mode,
            )

        # ==== Step 2: Process images with vision_image_processor for pixel_values ====
        # Images from dataset are torch.Tensor (C, H, W) in [0, 1] (already resized, padded)
        # Images from inference are np.ndarray, need to handle both
        # Convert to PIL and apply PrismaticImageProcessor (augmentation + normalize)
        all_pil_images = []
        num_cameras = 0

        for instance in instances:
            instance_images = []
            for key in instance.keys():
                if key in reverse_images_key:
                    img = instance[key]

                    # Convert to numpy if torch.Tensor
                    if isinstance(img, torch.Tensor):
                        img = img.cpu().numpy()

                    # Now img is np.ndarray in (C, H, W) format with float dtype in [0, 1]
                    # Transpose to (H, W, C) and convert to uint8
                    img = np.transpose(img, (1, 2, 0))  # (C, H, W) -> (H, W, C)
                    img = (img * 255).astype(np.uint8)
                    pil_img = Image.fromarray(img)

                    instance_images.append(pil_img)
            all_pil_images.extend(instance_images)
            if num_cameras == 0:
                num_cameras = len(instance_images)

        # Process all images with vision_image_processor (augmentation + normalize)
        pixel_values_list = []
        for pil_img in all_pil_images:
            pixel_values_list.append(self.vision_image_processor.apply_transform(pil_img, train=(self.phase == "train")))

        # Stack and reshape to (batch_size, num_cameras * channels, H, W)
        pixel_values = torch.stack(pixel_values_list, dim=0)
        batch_size = len(instances)
        pixel_values = pixel_values.reshape(batch_size, num_cameras, -1, pixel_values.shape[-2], pixel_values.shape[-1])
        pixel_values = pixel_values.reshape(batch_size, -1, pixel_values.shape[-2], pixel_values.shape[-1])

        # ==== Step 3: Build prompts and tokenize actions ====
        input_ids_sequence = []
        labels_sequence = []

        for idx, instance in enumerate(instances):
            prompt = instance[prompt_key]

            # Prepare normalized actions for this instance
            if self.phase == "train":
                current_action = normalized_actions_batch[idx, 0]  # First timestep
                future_actions = normalized_actions_batch[idx, 1:]  # Remaining timesteps

            # Build conversation prompt
            if self.use_minivlm:
                prompt_builder = QwenPromptBuilder("openvla")
                conversation = [
                    {"from": "human", "value": f"What action should the robot take to {prompt}?"},
                    {"from": "gpt", "value": ''},
                ]

                for turn in conversation:
                    prompt_builder.add_turn(turn["from"], turn["value"])

                input_ids = self.tokenizer(prompt_builder.get_prompt(), add_special_tokens=True).input_ids

                # Remove last 3 tokens as in original implementation
                if len(input_ids) >= 3:
                    input_ids = input_ids[:-3]

                # Tokenize actions if training
                if self.phase == "train":
                    future_actions_token_ids = self.action_tokenizer(future_actions, self.use_minivlm)
                    current_action_token_ids = self.action_tokenizer(current_action, self.use_minivlm)

                    action_chunk_token_ids = [current_action_token_ids] + future_actions_token_ids
                    flattened_action_token_ids = [item for sublist in action_chunk_token_ids for item in sublist]

                    # Pad or truncate to NUM_TOKENS
                    if NUM_TOKENS < len(flattened_action_token_ids):
                        input_ids = input_ids + flattened_action_token_ids[:NUM_TOKENS]
                    else:
                        remaining_length = NUM_TOKENS - len(flattened_action_token_ids)
                        extended_array = random.choices(flattened_action_token_ids, k=remaining_length)
                        input_ids = input_ids + flattened_action_token_ids + extended_array

                    labels = list(input_ids)
                    action_chunk_len = NUM_TOKENS

            else:
                prompt_builder = PurePromptBuilder("openvla")
                if self.phase == "train":
                    future_actions_string = ''.join(self.action_tokenizer(future_actions, use_minivlm=False))
                    current_action_string = self.action_tokenizer(current_action, use_minivlm=False)
                    action_chunk_string = current_action_string + future_actions_string

                    conversation = [
                        {"from": "human", "value": f"What action should the robot take to {prompt}?"},
                        {"from": "gpt", "value": action_chunk_string[0]},
                    ]
                    action_chunk_len = 1
                else:
                    conversation = [
                        {"from": "human", "value": f"What action should the robot take to {prompt}?"},
                        {"from": "gpt", "value": ""},
                    ]

                for turn in conversation:
                    prompt_builder.add_turn(turn["from"], turn["value"])

                input_ids = self.tokenizer(prompt_builder.get_prompt(), add_special_tokens=True).input_ids
                labels = list(input_ids)

            # Convert to tensor and set ignore indices
            input_ids = torch.tensor(input_ids)

            if self.phase == "train":
                labels = torch.tensor(labels)
                labels[: -(action_chunk_len + 1)] = IGNORE_INDEX
                if not self.predict_stop_token:
                    labels[-1] = IGNORE_INDEX
                labels_sequence.append(labels)

            input_ids_sequence.append(input_ids)

        # ==== Step 4: Prepare final outputs ====
        input_ids = self.pad_sequence(input_ids_sequence, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        input_ids = input_ids[:, : self.tokenizer.model_max_length]
        attention_mask = input_ids.ne(self.tokenizer.pad_token_id)

        processed["input_ids"] = input_ids
        processed["attention_mask"] = attention_mask
        processed["pixel_values"] = pixel_values
        processed["proprio"] = torch.from_numpy(normalized_state_batch.astype(np.float32, copy=False))

        if self.phase == "train":
            labels = self.pad_sequence(labels_sequence, batch_first=True, padding_value=IGNORE_INDEX)
            labels = labels[:, : self.tokenizer.model_max_length]
            processed["actions"] = torch.from_numpy(normalized_actions_batch.astype(np.float32, copy=False))
            processed["labels"] = labels

        return BatchFeature(data={**processed})

    def post_process(self, actions: torch.Tensor) -> np.ndarray:
        """
        Post-process predicted actions for inference:
        1. Unnormalize actions
        2. Restore from delta to absolute
        3. Remove padding dimensions
        """
        actions_np = actions.detach().cpu().numpy()

        # Unnormalize actions
        if self.normalization_mode != "none" and self.normalization_stats is not None:
            actions_np = self._unnormalize_actions_batch(
                actions_np,
                self._last_instances or [],
                stats_map=self.normalization_stats,
                shared_stats=self._shared_stats,
                mode=self.normalization_mode,
            )

#         # Restore from delta to absolute
#         if self._action_transform is not None:
#             if self._last_state_batch is None:
#                 raise ValueError(
#                     "Cannot restore actions to base coordinate frame: missing state information. "
#                     "Please provide `state` field when calling the processor in inference mode."
#                 )
#             actions_np = self._action_transform.restore(
#                 self._last_state_batch,
#                 actions_np,
#             )

        # Remove padding dimensions
        if self.valid_action_dim < actions_np.shape[-1]:
            actions_np = actions_np[..., : self.valid_action_dim]

        return actions_np