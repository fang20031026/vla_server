import dataclasses
from typing import ClassVar
from collections.abc import Callable, Mapping, Sequence
import flax.traverse_util as traverse_util
from typing import Optional, Any
from transformers import AutoProcessor

import einops
import numpy as np
import copy
import json
import numpydantic
import pydantic
import torch
import math
from PIL import Image

from src.utils import constant

@pydantic.dataclasses.dataclass
class NormStats:
    mean: numpydantic.NDArray
    std: numpydantic.NDArray
    q01: numpydantic.NDArray | None = None  # 1st quantile
    q99: numpydantic.NDArray | None = None  # 99th quantile

class _NormStatsDict(pydantic.BaseModel):
    norm_stats: dict[str, NormStats]



# @dataclasses.dataclass(frozen=True)
# class S1Inputs():
#     """Inputs for the S1 policy.

#     Expected inputs:
#     - images: dict[name, img] where img is [channel, height, width]. name must be in EXPECTED_CAMERAS.
#     - state: [14]
#     - actions: [action_horizon, 14]
#     """

#     # The action dimension of the model. Will be used to pad state and actions.
#     action_dim: int

#     # The expected cameras names. All input cameras must be in this set. Missing cameras will be
#     # replaced with black images and the corresponding `image_mask` will be set to False.
#     EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = ("cam_high", "cam_left_wrist", "cam_right_wrist", "cam_stereo")

#     def __call__(self, data: dict) -> dict:
#         # state = pad_to_dim(data["state"], self.action_dim)
#         data = _decode_s1(data)
#         # inputs = {}

#         # Get the state. We are padding from 14 to the model action dim.
#         state = pad_to_dim(data["state"], self.action_dim)
#         data["state"] = state
#         data['state_copy'] = copy.copy(state) # use in action tokenizer
#         return data

@dataclasses.dataclass(frozen=True)
class S1Inputs():
    """Inputs for the S1 policy.

    Expected inputs:
    - images: dict[name, img] where img is [channel, height, width]. name must be in EXPECTED_CAMERAS.
    - state: [14]
    - actions: [action_horizon, 14]
    """

    # The action dimension of the model. Will be used to pad state and actions.
    action_dim: int

    # The expected cameras names. All input cameras must be in this set. Missing cameras will be
    # replaced with black images and the corresponding `image_mask` will be set to False.
    EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = ("cam_high", "cam_left_wrist", "cam_right_wrist", "cam_stereo")

    def __call__(self, data: dict) -> dict:
        data = _decode_s1(data)
        inputs = {}

        # Get the state. We are padding from 14 to the model action dim.
        state = pad_to_dim(data["state"], self.action_dim)
        inputs["state"] = state

        images = {'cam_high': data['cam_high'], 'cam_left_wrist': data['cam_left_wrist'], 'cam_right_wrist': data['cam_right_wrist']}
        data['images'] = images

        if "images" in data.keys():
            in_images = data["images"]
            # if set(in_images) - set(self.EXPECTED_CAMERAS):
            #     raise ValueError(f"Expected images to contain {self.EXPECTED_CAMERAS}, got {tuple(in_images)}")

            # Assume that base image always exists.
            base_image = in_images["cam_high"]

            images = {
                "base_rgb": base_image,
            }
            image_masks = {
                "base_rgb": np.True_,
            }

            # Add the extra images.
            extra_image_names = {
                "left_wrist_rgb": "cam_left_wrist",
                "right_wrist_rgb": "cam_right_wrist",
                "det_mask": "det_mask",
                "obj_mask": "obj_mask",
            }

            for dest, source in extra_image_names.items():
                if source in in_images:
                    images[dest] = in_images[source]
                    image_masks[dest] = np.True_
                # else:
                #     images[dest] = np.zeros_like(base_image)
                #     image_masks[dest] = np.False_

            inputs.update({
                "images": images,
                # "images_mask": image_masks,
            })

        # Actions are only available during training.
        if "actions" in data:
            actions = np.asarray(data["actions"])
            inputs["actions"] = pad_to_dim(actions, self.action_dim)
        
        if 'prompt' in data:
            inputs['prompt'] = data['prompt'] # update_0305
        if 'finegrained_prompt' in data:
            inputs['finegrained_prompt'] = data['finegrained_prompt']
        if 'obj_bbox' in data:
            inputs['obj_bbox'] = data['obj_bbox']
        if 'det_bbox' in data:
            inputs['det_bbox'] = data['det_bbox']
        if 'messages' in data:
            inputs['messages'] = data['messages']
        if 'waypoints_state' in data:
            inputs['waypoints_state'] = data['waypoints_state']
        if 'waypoints_action' in data:
            inputs['waypoints_action'] = data['waypoints_action']
        if 'obj_keypoints' in data:
            inputs['obj_keypoints'] = data['obj_keypoints']
        if 'det_keypoints' in data:
            inputs['det_keypoints'] = data['det_keypoints']
        if 'frame_ratio' in data:
            inputs['frame_ratio'] = data['frame_ratio']
        if 'caption' in data:
            inputs['caption'] = data['caption']
        if 'reasoning' in data:
            inputs['reasoning'] = data['reasoning']
        if 'stage' in data:
            inputs['stage'] = data['stage']

        inputs['state_copy'] = copy.copy(state) # use in action tokenizer
        if 'actions' in inputs:
            inputs['actions_copy'] = copy.copy(inputs['actions'])

        # reasoning
        for key in ['keypoints', 'bboxes', 'finegrained_prompt_reasoning', 'subtask_reasoning', 'alternative_prompt', 'alternative_finegrained_prompt', \
                    'last_finegrained_prompt', 'last_finegrained_prompt_completion', 'next_finegrained_prompt', 'next_alternative_finegrained_prompt', \
                    'next_finegrained_prompt_reasoning', 'finegrained_percent', 'motion_vectors']:
            if key in data:
                inputs[key] = data[key]
        
        return inputs


@dataclasses.dataclass(frozen=True)
class S1Outputs():
    """Outputs for the S1 policy."""

    # If true, will adapt the joint and gripper values to match the pi runtime.

    def __call__(self, data: dict) -> dict:
        return data

@dataclasses.dataclass(frozen=True)
class DeltaActionsSO3():
    """
    针对 block 结构如 [9, 9, -1, 9, -1, -3] 的 delta 动作转换
    """
    mask: Sequence[bool] | None
    structure: Sequence[int] = dataclasses.field(default_factory=lambda: [9, 9, -1, 9, -1, -3])  # 默认你的结构

    def __call__(self, data):
        if "actions" not in data or self.mask is None:
            return data

        state, actions = data["state"], data["actions"]
        # print(state.shape)
        # print(actions.shape)
        mask = np.asarray(self.mask)
        assert actions.shape[1] == mask.shape[0], "mask长度应等于动作维数"

        new_actions = actions.copy()
        idx = 0
        for block in self.structure:
            if block > 0:
                # 处理 9 维 block（3 xyz + 6 so3）
                # xyz: 3维
                new_actions[..., idx:idx+3] -= state[..., idx:idx+3]
                # so3: 6维 delta
                so3_act = actions[..., idx+3:idx+9]
                so3_state = state[..., idx+3:idx+9]
                mat_act = so3_6d_to_matrix(so3_act)
                mat_state = so3_6d_to_matrix(so3_state)
                delta_mat = np.matmul(mat_act, np.swapaxes(mat_state, -2, -1))
                delta_6d = matrix_to_so3_6d(delta_mat)
                new_actions[..., idx+3:idx+9] = delta_6d
                idx += block
            elif block < 0:
                # 负值：跳过这些维度或者直接mask相减
                for j in range(idx, idx + abs(block)):
                    if mask[j]:
                        new_actions[..., j] -= state[..., j]
                idx += abs(block)

        data["actions"] = new_actions
        return data

@dataclasses.dataclass(frozen=True)
class AbsoluteActionsSO3():
    """
    delta action 还原为 absolute action，xyz直接加，so3(6d)用李群乘法还原，支持block结构。
    """
    mask: Sequence[bool] | None
    structure: Sequence[int] = dataclasses.field(default_factory=lambda: [9, 9, -1, 9, -1, -3])

    def __call__(self, data):
        if "actions" not in data or self.mask is None:
            return data
        state, actions = data["state"], data["actions"]
        mask = np.asarray(self.mask)
        assert actions.shape[1] == mask.shape[0], "mask长度应等于动作维数"

        new_actions = actions.copy()

        idx = 0
        for block in self.structure:
            if block > 0:
                # xyz: 3维，绝对动作 = delta + state
                new_actions[..., idx:idx+3] += state[..., idx:idx+3]
                # so3: 6维，delta(6d)+state(6d) -> abs(6d)
                delta_6d = actions[..., idx+3:idx+9]
                state_6d = state[..., idx+3:idx+9]
                delta_mat = so3_6d_to_matrix(delta_6d)
                state_mat = so3_6d_to_matrix(state_6d)
                abs_mat = np.matmul(delta_mat, state_mat)  # 注意顺序
                abs_6d = matrix_to_so3_6d(abs_mat)
                new_actions[..., idx+3:idx+9] = abs_6d

                idx += block

            elif block < 0:
                # 负数block，直接mask为True部分相加
                for j in range(idx, idx + abs(block)):
                    if mask[j]:
                        new_actions[..., j] += state[..., j]
                idx += abs(block)

        data["actions"] = new_actions
        return data

@dataclasses.dataclass(frozen=True)
class Normalize():
    norm_stats: NormStats | None
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    # use_quantiles: bool = False
    # If true, will raise an error if any of the keys in the norm stats are not present in the data.
    strict: bool = False
    normalization_mode: str = "mean_std" # "mean_std" or "quantile"

    def __post_init__(self):
        if self.norm_stats is not None and self.normalization_mode == "quantile":
            _assert_quantile_stats(self.norm_stats)

    def __call__(self, data):
        if self.norm_stats is None:
            return data

        return apply_tree(
            data,
            self.norm_stats,
            self._normalize_quantile if self.normalization_mode == "quantile" else self._normalize,
            strict=self.strict,
        )

    def _normalize(self, x, stats: NormStats):
        return (x - stats.mean) / (stats.std + 1e-6)

    def _normalize_quantile(self, x, stats: NormStats):
        assert stats.q01 is not None
        assert stats.q99 is not None
        return (x - stats.q01) / (stats.q99 - stats.q01 + 1e-6) * 2.0 - 1.0

@dataclasses.dataclass(frozen=True)
class Unnormalize():
    norm_stats: NormStats | None
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantiles: bool = False
    normalization_mode: str = "mean_std" # "mean_std" or "quantile"

    def __post_init__(self):
        if self.norm_stats is not None and self.normalization_mode == "quantile":
            _assert_quantile_stats(self.norm_stats)

    def __call__(self, data):
        if self.norm_stats is None:
            return data

        # Make sure that all the keys in the norm stats are present in the data.
        return apply_tree(
            data,
            self.norm_stats,
            self._unnormalize_quantile if self.normalization_mode == "quantile" else self._unnormalize,
            strict=True,
        )

    def _unnormalize(self, x, stats: NormStats):
        return x * (stats.std + 1e-6) + stats.mean

    def _unnormalize_quantile(self, x, stats: NormStats):
        assert stats.q01 is not None
        assert stats.q99 is not None
        return (x + 1.0) / 2.0 * (stats.q99 - stats.q01 + 1e-6) + stats.q01

@dataclasses.dataclass(frozen=True)
class ResizeImages():
    height: int
    width: int
    def __call__(self, data):
        data["images"] = {k: resize_with_pad(v, self.height, self.width) for k, v in data["images"].items()}
        return data

@dataclasses.dataclass(frozen=True)
class InferenceDPInput():
    with_padding_torso: bool = False
    processor: Optional[AutoProcessor] = None
    double_hands_only: bool = False
    def __call__(self, data):
        if "messages" in data:
            messages = data.pop("messages", None)
        else:
            messages = [
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "Fake sys prompt."},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "image"},
                        {"type": "image"},
                        {"type": "text", "text": "This is a fake prompt."},
                        {"type": "state"},
                    ],
                }
            ]
            print('No messages received, this should not be ignored if you are not warming up your model.')
        
        state = data["state"]
        discretized_state = np.digitize(state, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
        if self.with_padding_torso and not self.double_hands_only:
            # 前9维直接设为 257 (比 -1-255 的正常范围大1，表示“占位”)
            discretized_state[:9] = 257
        state_str = " ".join(map(str, discretized_state))

        # apply chat template but not tokenize
        text = self.processor.apply_chat_template(
            messages, toeknize = False, add_generation_prompt=True
        )
        
        
        # replace state pad token with state string
        while constant.DEFAULT_STATE_TOKEN in text:
            assert state_str is not None
            text = text.replace(
                constant.DEFAULT_STATE_TOKEN,
                state_str,
                1,
            )
        
        while constant.DEFAULT_WAYPOINT_TOKEN in text:
            if 'waypoint_state_str' not in data:
                waypoints_state = data["waypoints_state"].cpu().numpy()
                normalized_waypoints_state = convert_to_qwen25vl_format(waypoints_state, 720, 1280)
                waypoints_state_str = f"({normalized_waypoints_state[0]}, {normalized_waypoints_state[1]}), ({normalized_waypoints_state[2]}, {normalized_waypoints_state[3]})"
            else:
                waypoints_state_str = data['waypoint_state_str']
            text = text.replace(
                constant.DEFAULT_WAYPOINT_TOKEN,
                waypoints_state_str,
                1,
            )
        
        if (images_names := data.pop("images_names", None)) is None:
            images_names = ["base_rgb", "left_wrist_rgb", "right_wrist_rgb"]
        images = [data["images"][image_name] for image_name in images_names]
        
        # images_names = ['cam_high', 'cam_left_wrist', 'cam_right_wrist']
        # images = [data[image_name] for image_name in images_names]
        
        # inputs = self.processor(text=[text], images=images, padding=True, return_tensors="pt").to('cuda')
        
        inputs = {}
        inputs['images'] = images
        inputs['text'] = text
        inputs['state'] = state

        if 'motion_vectors' in data.keys():
            inputs['motion_vectors'] = data['motion_vectors']['cam_high']

        return inputs

@dataclasses.dataclass(frozen=True)
class InferenceDPOutput():
    processor: Optional[AutoProcessor] = None
    
    def __call__(self, data):
        if data["input_ids"] is not None and data["vlm_outputs"] is not None:
            input_ids = data["input_ids"]
            output_ids = data["vlm_outputs"]
            generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(input_ids, output_ids)]
        else:
            generated_ids = None
        output = {}
        if generated_ids:
            output_text = self.processor.batch_decode(generated_ids, skip_special_tokens=False, clean_up_tokenization_spaces=True)
            if 'completion' in output_text[0].lower():
                completion_pred = output_text[0].split('completion: ')[-1].split(',')[0]
            else:
                completion_pred = None
            if 'next finegrained prompt' in output_text[0].lower():
                if '<|think_start|>' in output_text[0]:
                    next_finegrained_prompt_pred = output_text[0].split('<|think_start|>')[-1].split('<|think_end|>')[0]
                else:
                    next_finegrained_prompt_pred = output_text[0].split('next finegrained prompt: ')[-1].split('<|action_start|>')[0]
            else:
                next_finegrained_prompt_pred = None
            reason_content = output_text[0].split('<|im_end|>')[0] if 'Reasoning: ' in output_text[0] else None
        output['actions'] = data['actions']
        output['state'] = data['state']
        output['label'] = data['label']
        output['text_pred'] = output_text[0] if generated_ids else None
        output['completion_pred'] = completion_pred if generated_ids else None
        output['next_finegrained_prompt_pred'] = next_finegrained_prompt_pred if generated_ids else None
        output['reason_content'] = reason_content if generated_ids else None
        return output

def so3_6d_to_matrix(so3_6d):
    x_raw = so3_6d[..., 0:3]
    y_raw = so3_6d[..., 3:6]

    x = x_raw / np.linalg.norm(x_raw, axis=-1, keepdims=True)
    z = np.cross(x, y_raw)
    z = z / np.linalg.norm(z, axis=-1, keepdims=True)
    y = np.cross(z, x)
    mat = np.stack([x, y, z], axis=-2)
    return mat

def matrix_to_so3_6d(matrix):
    r1 = matrix[..., 0, :]
    r2 = matrix[..., 1, :]
    return np.concatenate([r1, r2], axis=-1)

def _decode_s1(data: dict) -> dict:
    # state is [left_arm_joint_angles, right_arm_joint_angles, left_arm_gripper, right_arm_gripper]
    # dim sizes: [6, 1, 6, 1]
    image_names = ['cam_high', 'cam_left_wrist', 'cam_right_wrist']
    state = np.asarray(data["state"])

    def convert_image(img):
        img = np.asarray(img)
        # Convert to uint8 if using float images.
        if np.issubdtype(img.dtype, np.floating):
            img = (255 * img).astype(np.uint8)
        # Convert from [channel, height, width] to [height, width, channel].
        shape = img.shape
        if len(shape) == 3 and shape[0] == 3:
            return einops.rearrange(img, "c h w -> h w c")
        else:
            return img

    images_dict = {name: convert_image(data[name]) for name in image_names}
    data.update(images_dict)

    # if "images" in data.keys():
    #     images = data["images"]
    #     images_dict = {name: convert_image(img) for name, img in images.items()}
    #     data["images"] = images_dict
    
    data["state"] = state
    return data

def pad_to_dim(x: np.ndarray, target_dim: int, axis: int = -1) -> np.ndarray:
    """Pad an array to the target dimension with zeros along the specified axis."""
    current_dim = x.shape[axis]
    if current_dim < target_dim:
        pad_width = [(0, 0)] * len(x.shape)
        pad_width[axis] = (0, target_dim - current_dim)
        return np.pad(x, pad_width)
    return x

def deserialize_json(data: str) -> dict[str, NormStats]:
    """Deserialize the running statistics from a JSON string."""
    return _NormStatsDict(**json.loads(data)).norm_stats

def _assert_quantile_stats(norm_stats: NormStats) -> None:
    for k, v in flatten_dict(norm_stats).items():
        if v.q01 is None or v.q99 is None:
            raise ValueError(
                f"quantile stats must be provided if use_quantile_norm is True. Key {k} is missing q01 or q99."
            )
        
def flatten_dict(tree):
    """Flatten a nested dictionary. Uses '/' as the separator."""
    return traverse_util.flatten_dict(tree, sep="/")

def unflatten_dict(tree):
    """Unflatten a flattened dictionary. Assumes that '/' was used as a separator."""
    return traverse_util.unflatten_dict(tree, sep="/")

def apply_tree(
    tree, selector, fn, *, strict: bool = False
):
    tree = flatten_dict(tree)
    selector = flatten_dict(selector)

    def transform(k: str, v):
        if k in selector:
            return fn(v, selector[k])
        return v

    if strict:
        for k in selector:
            if k not in tree:
                raise ValueError(f"Selector key {k} not found in tree")

    return unflatten_dict({k: transform(k, v) for k, v in tree.items()})

def num2char(prompt, remove_hand_terms=False):
    if prompt is not None and isinstance(prompt, torch.Tensor):
        if prompt.shape[0] == 1:
            prompt = prompt[0]
        string = ''.join(chr(num) for num in prompt.numpy())
        prompt = string.split('\0')[0]
        if remove_hand_terms:
            for word in ["the left hand", "the right hand", "the left arm", "the right arm"]:
                prompt = prompt.replace(word, "")
        prompt = " ".join(prompt.split("_"))
        prompt = " ".join(prompt.split())
    return prompt

def convert_to_qwen25vl_format(bbox, orig_height, orig_width, factor=28, min_pixels=3136, max_pixels=50176):
    new_height, new_width = smart_resize(orig_height, orig_width, factor, min_pixels, max_pixels)
    scale_w = new_width / orig_width
    scale_h = new_height / orig_height

    x1, y1, x2, y2 = bbox
    x1_new = round(x1 * scale_w)
    y1_new = round(y1 * scale_h)
    x2_new = round(x2 * scale_w)
    y2_new = round(y2 * scale_h)

    x1_new = max(0, min(x1_new, new_width - 1))
    y1_new = max(0, min(y1_new, new_height - 1))
    x2_new = max(0, min(x2_new, new_width - 1))
    y2_new = max(0, min(y2_new, new_height - 1))

    return [x1_new, y1_new, x2_new, y2_new]

def smart_resize(
    height: int, width: int, factor: int = 28, min_pixels=3136, max_pixels=50176
):
    """Rescales the image so that the following conditions are met:
    1. Both dimensions (height and width) are divisible by 'factor'.
    2. The total number of pixels is within the range ['min_pixels', 'max_pixels'].
    3. The aspect ratio of the image is maintained as closely as possible.
    """
    if height < factor or width < factor:
        raise ValueError(f"height:{height} or width:{width} must be larger than factor:{factor}")
    elif max(height, width) / min(height, width) > 200:
        raise ValueError(
            f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}"
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar

def make_bool_mask(dims: list) -> tuple[bool, ...]:
    """Make a boolean mask for the given dimensions.

    Example:
        make_bool_mask(2, -2, 2) == (True, True, False, False, True, True)
        make_bool_mask(2, 0, 2) == (True, True, True, True)

    Args:
        dims: The dimensions to make the mask for.

    Returns:
        A tuple of booleans.
    """
    result = []
    for dim in dims:
        if dim > 0:
            result.extend([True] * (dim))
        else:
            result.extend([False] * (-dim))
    return tuple(result)

def resize_with_pad(images: np.ndarray, height: int, width: int, method=Image.BILINEAR) -> np.ndarray:
    """Replicates tf.image.resize_with_pad for multiple images using PIL. Resizes a batch of images to a target height.

    Args:
        images: A batch of images in [..., height, width, channel] format.
        height: The target height of the image.
        width: The target width of the image.
        method: The interpolation method to use. Default is bilinear.

    Returns:
        The resized images in [..., height, width, channel].
    """
    # If the images are already the correct size, return them as is.
    if images.shape[-3:-1] == (height, width):
        return images

    original_shape = images.shape

    images = images.reshape(-1, *original_shape[-3:])
    resized = np.stack([_resize_with_pad_pil(Image.fromarray(im), height, width, method=method) for im in images])
    return resized.reshape(*original_shape[:-3], *resized.shape[-3:])

def _resize_with_pad_pil(image: Image.Image, height: int, width: int, method: int) -> Image.Image:
    """Replicates tf.image.resize_with_pad for one image using PIL. Resizes an image to a target height and
    width without distortion by padding with zeros.

    Unlike the jax version, note that PIL uses [width, height, channel] ordering instead of [batch, h, w, c].
    """
    cur_width, cur_height = image.size
    if cur_width == width and cur_height == height:
        return image  # No need to resize if the image is already the correct size.

    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)
    resized_image = image.resize((resized_width, resized_height), resample=method)

    zero_image = Image.new(resized_image.mode, (width, height), 0)
    pad_height = max(0, int((height - resized_height) / 2))
    pad_width = max(0, int((width - resized_width) / 2))
    zero_image.paste(resized_image, (pad_width, pad_height))
    assert zero_image.size == (width, height)
    return zero_image
