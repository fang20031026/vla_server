import dataclasses
import numpy as np
import einops
from typing import Any, Protocol, TypeAlias, TypeVar, runtime_checkable
from collections.abc import Sequence
import albumentations as A
import cv2
from vla.utils import normalize as _normalize
from vla.utils import image_tools
from vla.utils import geometry as _geometry
from vla.utils import tree as _tree
from vla.utils import tokenizer as _tokenizer
from transformers import AutoProcessor

DataDict: TypeAlias = dict[str, Any]
NormStats: TypeAlias = _normalize.NormStats

# Public exports of this module
__all__ = [
    "DataTransformFn",
    "Group",
    "CompositeTransform",
    "compose",
    "RepackTransform",
    "PromptFromLeRobotTask",
    "PromptFromMutiLeRobotTask",
    "pad_to_dim",
    "make_bool_mask",
    "InjectDefaultPrompt",
    "ResizeImages",
    "ConvertImageToFloat",
    "ConvertHWCToCHW",
    "DeltaActions",
    "AbsoluteActions",
    "DeltaActions_so3",
    "AbsoluteActions_so3",
    "Normalize",
    "Unnormalize",
    "RemoveStrings",
    "TokenizePrompt",
]

T = TypeVar("T")
S = TypeVar("S")
# Dataset transforms


@runtime_checkable
class DataTransformFn(Protocol):
    def __call__(self, data: DataDict) -> DataDict:
        """Apply transformation to the data.

        Args:
            data: The data to apply the transform to. This is a possibly nested dictionary that contains
                unbatched data elements. Each leaf is expected to be a numpy array. Using JAX arrays is allowed
                but not recommended since it may result in extra GPU memory usage inside data loader worker
                processes.

        Returns:
            The transformed data. Could be the input `data` that was modified in place, or a new data structure.
        """

@dataclasses.dataclass(frozen=True)
class Group:
    """A group of transforms."""

    # Transforms that are applied to the model input data.
    inputs: Sequence[DataTransformFn] = ()

    # Transforms that are applied to the model output data.
    outputs: Sequence[DataTransformFn] = ()

    def push(self, *, inputs: Sequence[DataTransformFn] = (), outputs: Sequence[DataTransformFn] = ()) -> "Group":
        """Append transforms to the group and return a new group.

        Args:
            inputs: Appended to the *end* of the current input transforms.
            outputs: Appended to the *beginning* of the current output transforms.

        Returns:
            A new group with the appended transforms.
        """
        return Group(inputs=(*self.inputs, *inputs), outputs=(*outputs, *self.outputs))

@dataclasses.dataclass(frozen=True)
class CompositeTransform(DataTransformFn):
    """A composite transform that applies a sequence of transforms in order."""

    transforms: Sequence[DataTransformFn]

    def __call__(self, data: DataDict) -> DataDict:
        for transform in self.transforms:
            data = transform(data)
        return data
    
def compose(transforms: Sequence[DataTransformFn]) -> DataTransformFn:
    """Compose a sequence of transforms into a single transform."""
    return CompositeTransform(transforms)

@dataclasses.dataclass(frozen=True)
class RepackTransform(DataTransformFn):
    """Repacks an input dictionary into a new dictionary.

    Repacking is defined using a dictionary where the keys are the new keys and the values
    are the flattened paths to the old keys. We use '/' as the separator during flattening.

    Example:
    {
        "images": {
            "cam_high": "observation.images.top",
            "cam_low": "observation.images.bottom",
        },
        "state": "observation.state",
        "actions": "action",
    }
    """

    structure: Any

    def __call__(self, data: DataDict) -> DataDict:
        flat_item = _tree.flatten_dict(data)
        return _tree.tree_map(lambda k: flat_item[k], self.structure)

@dataclasses.dataclass(frozen=True)
class PromptFromLeRobotTask(DataTransformFn):
    """Extracts a prompt from the current LeRobot dataset task."""

    # Contains the LeRobot dataset tasks (dataset.meta.tasks).
    tasks: dict[int, str]

    def __call__(self, data: DataDict) -> DataDict:
        if "task_index" not in data:
            raise ValueError('Cannot extract prompt without "task_index"')

        task_index = int(data["task_index"])
        if (prompt := self.tasks.get(task_index)) is None:
            raise ValueError(f"{task_index=} not found in task mapping: {self.tasks}, {data}")
        # for prompt augmentation
        if isinstance(prompt, (list, tuple)):
            prompt = str(np.random.choice(prompt))
        return {**data, "prompt": prompt}
    
@dataclasses.dataclass(frozen=True)
class PromptFromMutiLeRobotTask(PromptFromLeRobotTask):
    """Extracts a prompt from the current LeRobot dataset task."""

    # Contains the LeRobot dataset tasks of different dataset.
    tasks: list

    def __call__(self, data: DataDict) -> DataDict:
        if "task_index" not in data:
            raise ValueError('Cannot extract prompt without "task_index"')
        dataset_index = data['dataset_index']
        task_index = int(data["task_index"])
        if (prompt := self.tasks[dataset_index].get(task_index)) is None:
            raise ValueError(f"{task_index=} not found in task mapping: {self.tasks[dataset_index]}, {data}")
        # for prompt augmentation
        if isinstance(prompt, (list, tuple)):
            prompt = str(np.random.choice(prompt))
        return {**data, "prompt": prompt}
 
@dataclasses.dataclass(frozen=True)
class TokenizePrompt(DataTransformFn):
    tokenizer: _tokenizer.PaligemmaTokenizer
    discrete_state_input: bool = False

    def __call__(self, data: DataDict) -> DataDict:
        if (prompt := data.pop("prompt", None)) is None:
            raise ValueError("Prompt is required")

        if self.discrete_state_input:
            if (state := data.get("state", None)) is None:
                raise ValueError("State is required.")
        else:
            state = None

        if not isinstance(prompt, str):
            prompt = prompt.item()

        tokens, token_masks = self.tokenizer.tokenize(prompt, state)
        return {**data, "tokenized_prompt": tokens, "tokenized_prompt_mask": token_masks}


@dataclasses.dataclass(frozen=True)
class ProcessorInput(DataTransformFn):
    processor: AutoProcessor | None

    def __call__(self, data: DataDict) -> DataDict:
        if self.processor is None:
            return data
        return self.processor(data)

@dataclasses.dataclass(frozen=True)
class ActionIsPad(DataTransformFn):
    info_dict: dict
    action_key: str

    def __call__(self, data: DataDict) -> DataDict:
        repo_id = data["repo_id"]
        info = self.info_dict[repo_id]
        action_names = info["features"][self.action_key]["names"]
        action_is_pad = np.ones(len(action_names))
        for idx, name in enumerate(action_names):
            if "padding" in name:
                action_is_pad[idx] = 0
        return {**data, "action_is_pad": action_is_pad}

def pad_to_dim(x: np.ndarray, target_dim: int, axis: int = -1) -> np.ndarray:
    """Pad an array to the target dimension with zeros along the specified axis."""
    current_dim = x.shape[axis]
    if current_dim < target_dim:
        pad_width = [(0, 0)] * len(x.shape)
        pad_width[axis] = (0, target_dim - current_dim)
        return np.pad(x, pad_width)
    return x


def make_bool_mask(*dims: int) -> tuple[bool, ...]:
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


@dataclasses.dataclass(frozen=True)
class InjectDefaultPrompt(DataTransformFn):
    prompt: str | None

    def __call__(self, data: DataDict) -> DataDict:
        if "prompt" not in data:
            if self.prompt is None:
                raise ValueError("prompt is required but not found in data and no default prompt provided")
            data["prompt"] = self.prompt
        
        if not isinstance(data["prompt"], str):
            raise ValueError("prompt must be a string")
        return data
    
@dataclasses.dataclass(frozen=True)
class ResizeImages(DataTransformFn):
    height: int
    width: int

    def __call__(self, data: DataDict) -> DataDict:
        if "images" not in data:
            return data
        data["images"] = {
            k: image_tools.resize_with_pad(np.asarray(v), self.height, self.width)
            for k, v in data["images"].items()
        }
        return data

@dataclasses.dataclass(frozen=True)
class ConvertImageToFloat(DataTransformFn):
    src_min: float = 0.0
    src_max: float = 255.0
    tgt_min: float = -1.0
    tgt_max: float = 1.0
    clip: bool = True
    eps: float = 1e-8

    def __call__(self, data: DataDict) -> DataDict:
        if "images" not in data:
            return data
        def _convert(v):
            arr = np.asarray(v, dtype=np.float32)
            if self.clip:
                arr = np.clip(arr, self.src_min, self.src_max)
            scaled = (arr - self.src_min) / (self.src_max - self.src_min + self.eps)
            return scaled * (self.tgt_max - self.tgt_min) + self.tgt_min

        data["images"] = {k: _convert(v) for k, v in data["images"].items()}
        return data

@dataclasses.dataclass(frozen=True)
class ConvertHWCToCHW(DataTransformFn):
    def __call__(self, data: DataDict) -> DataDict:
        if "images" not in data:
            return data
        data["images"] = {k: np.asarray(v).transpose(2, 0, 1) for k, v in data["images"].items()}
        return data

@dataclasses.dataclass(frozen=True)
class AugmentImages(DataTransformFn):
    head_tf: A.Compose = dataclasses.field(default_factory=lambda: A.Compose([
            A.Rotate(limit=5, interpolation=cv2.INTER_LINEAR, border_mode=cv2.BORDER_REFLECT_101, p=1.0),
            A.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5, hue=0, p=1.0),
        ]))
    wrist_tf: A.Compose = dataclasses.field(default_factory=lambda: A.Compose([
            A.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5, hue=0, p=1.0),
        ]))

    def __call__(self, data: DataDict) -> DataDict:
        if "images" not in data:
            return data
        for k, v in data["images"].items():
            if "wrist" in k and data["image_masks"][k]:
                data["images"][k] = self.wrist_tf(image = v)["image"]
            elif "base" in k and data["image_masks"][k]:
                resize_crop_tf = A.RandomResizedCrop(size=(v.shape[0], v.shape[1]),
                    scale=(0.95, 1.0), ratio=(1.0, 1.0), interpolation=cv2.INTER_LINEAR, p=1.0)
                data["images"][k] = resize_crop_tf(image = v)["image"]
                data["images"][k] = self.head_tf(image = data["images"][k])["image"]
        return data

@dataclasses.dataclass(frozen=True)
class DeltaActions(DataTransformFn):
    """Repacks absolute actions into delta action space."""

    # Integer segments specifying how to build the boolean mask via `make_bool_mask`.
    # If None, this transform is a no-op.
    # Example: (7, -1, 24) -> first 7 True, then 1 False, then 24 True
    mask: Sequence[int] | None

    def __call__(self, data: DataDict) -> DataDict:
        if "actions" not in data or self.mask is None:
            return data

        state, actions = data["state"], data["actions"]
        bool_mask = make_bool_mask(*self.mask)
        mask = np.asarray(bool_mask)
        dims = mask.shape[-1]
        actions[..., :dims] -= np.expand_dims(np.where(mask, state[..., :dims], 0), axis=-2)
        data["actions"] = actions

        return data

@dataclasses.dataclass(frozen=True)
class AbsoluteActions(DataTransformFn):
    """Repacks delta actions into absolute action space."""

    # Integer segments specifying how to build the boolean mask via `make_bool_mask`.
    # If None, this transform is a no-op.
    # Example: (7, -1, 24) -> first 7 True, then 1 False, then 24 True
    mask: Sequence[int] | None

    def __call__(self, data: DataDict) -> DataDict:
        if "actions" not in data or self.mask is None:
            return data

        state, actions = data["state"], data["actions"]
        bool_mask = make_bool_mask(*self.mask)
        mask = np.asarray(bool_mask)
        dims = mask.shape[-1]
        actions[..., :dims] += np.expand_dims(np.where(mask, state[..., :dims], 0), axis=-2)
        data["actions"] = actions

        return data


@dataclasses.dataclass(frozen=True)
class DeltaActions_so3(DataTransformFn):
    """Repacks absolute actions into delta action space."""

    # Boolean mask for the action dimensions to be repacked into delta action space. Length
    # can be smaller than the actual number of dimensions. If None, this transform is a no-op.
    # See `make_bool_mask` for more details.
    mask: Sequence[int] | None
    axis: str = "self"
    state_trans_head: bool = False
    def compute_state_xyz_so3(self,P1,P3 = None):

        R1 = _geometry.so3_to_matrix(P1[3:]).reshape(3, 3)
        T_1 = np.array(P1[:3])
        if P3 is not None:
            P3 = np.squeeze(P3)
            if self.axis == "head_so3":
                R3 = _geometry.so3_to_matrix(P3[3:]).reshape(3, 3)
                T_3 = np.array(P3[:3])
                R1 = R3.T @ R1
                T_1 = R3.T @ (T_1 - T_3)

        return np.concatenate([T_1 , _geometry.matrix_to_so3(R1)])

    def compute_change_xyz_so3(self,P1, P2,P3 =None):

        R1 = _geometry.so3_to_matrix(P1[3:]).reshape(3, 3)
        R2 = _geometry.so3_to_matrix(P2[3:]).reshape(3, 3)

        T_1 = np.array(P1[:3])
        T_2 = np.array(P2[:3])

        if self.axis == "self":
            # 计算旋转矩
            R_d = R1.T @ R2
            T_d = R1.T @ (T_2 - T_1)


        else:
            R_d = R2 @ R1.T
            T_d = (T_2 - T_1)
            if P3 is not None:
                P3 = np.squeeze(P3)
                if self.axis == "head_so3":
                    R3 = _geometry.so3_to_matrix(P3[3:]).reshape(3, 3)
                    R_d = R3.T @ R_d @ R3
                    T_d = R3.T @ T_d


                elif self.axis == "head_quat":
                    R3 = _geometry.quat_to_matrix(P3[3:]).reshape(3, 3)
                    R_d = R3.T @ R_d @ R3
                    T_d = R3.T @ T_d

        return np.concatenate([T_d , _geometry.matrix_to_so3(R_d)])

    def compute_change_xyz_so3_list(self, P1, P2, P3=None):
        so3_delta_list = []
        for P2_now in P2:
            so3_delta_list += [self.compute_change_xyz_so3(P1, P2_now,P3)]
        so3_delta = np.array(so3_delta_list)
        return so3_delta

    def __call__(self, data: DataDict) -> DataDict:
        if "actions" not in data or self.mask is None:
            if self.state_trans_head:
                state = data["state"]
                last_idx = 0
                head_poses = data["head_so3_poses"]
                for idx,num in enumerate(self.mask):
                    cur_idx = last_idx + abs(num)
                    if num == 9:
                        state[...,last_idx:cur_idx] = self.compute_state_xyz_so3(state[...,last_idx:cur_idx],head_poses)
                    last_idx = cur_idx
                data["state"] = state
            return data

        state, actions = data["state"], data["actions"]
        last_idx = 0
        head_poses = None
        if self.axis == "head_so3" :
            head_poses = data["head_so3_poses"]
        elif self.axis == "head_quat" :
            head_poses = data["head_quat_poses"]
        
        for idx,num in enumerate(self.mask):
            cur_idx = last_idx + abs(num)
            if num == 9:
                actions[...,last_idx:cur_idx] = self.compute_change_xyz_so3_list(state[...,last_idx:cur_idx], actions[...,last_idx:cur_idx],head_poses)
                if self.state_trans_head:
                    state[...,last_idx:cur_idx] = self.compute_state_xyz_so3(state[...,last_idx:cur_idx],head_poses)


            last_idx = cur_idx
        data["actions"] = actions
        data["state"] = state

        return data


@dataclasses.dataclass(frozen=True)
class AbsoluteActions_so3(DataTransformFn):
    """Repacks delta actions into absolute action space."""

    # Boolean mask for the action dimensions to be repacked into absolute action space. Length
    # can be smaller than the actual number of dimensions. If None, this transform is a no-op.
    # See `make_bool_mask` for more details.
    mask: Sequence[int] | None
    axis: str = "self"

    def compute_add_xyz_so3(self, P1, Pd,P3=None):

        R1 = _geometry.so3_to_matrix(P1[3:]).reshape(3, 3)
        R_d = _geometry.so3_to_matrix(Pd[3:]).reshape(3, 3)

        T_1 = np.array(P1[:3])
        T_d = np.array(Pd[:3])

        if self.axis == "self":
            # 计算旋转矩
            R2 = R1 @ R_d
            T_2 = R1 @ T_d + T_1
        else:
            if P3 is not None:
                if self.axis == "head_so3":
                    R3 = _geometry.so3_to_matrix(P3[3:]).reshape(3, 3)
                    # print(R_d)
                    R_d = R3 @ R_d @ R3.T
                    T_d = R3 @ T_d
                elif self.axis == "head_quat":
                    R3 = _geometry.quat_to_matrix(P3[3:]).reshape(3, 3)
                    R_d = R3 @ R_d @ R3.T
                    T_d = R3 @ T_d
            R2 = R_d @ R1
            T_2 = T_d + T_1


        return np.concatenate([T_2, _geometry.matrix_to_so3(R2)])

    def compute_add_xyz_so3_list(self, P1, Pd,P3=None):
        P2_list = []
        for Pd_now in Pd:
            P2_list += [self.compute_add_xyz_so3(P1, Pd_now,P3)]
        P2 = np.array(P2_list)
        return P2

    def __call__(self, data: DataDict) -> DataDict:
        if "actions" not in data or self.mask is None:
            return data

        state, actions = data["state"], data["actions"]
        last_idx = 0

        head_poses = None
        if self.axis == "head_so3" :
            head_poses = data["head_so3_poses"]
        elif self.axis == "head_quat" :
            head_poses = data["head_quat_poses"]

        for idx,num in enumerate(self.mask):
            cur_idx = last_idx + abs(num)
            if num == 9:
                actions[...,last_idx:cur_idx] = self.compute_add_xyz_so3_list(state[...,last_idx:cur_idx], actions[...,last_idx:cur_idx],head_poses)

            last_idx = cur_idx
        data["actions"] = actions

        return data

@dataclasses.dataclass(frozen=True)
class Normalize(DataTransformFn):
    norm_stats: Any | None
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantiles: bool = False
    # If true, will raise an error if any of the keys in the norm stats are not present in the data.
    strict: bool = False

    @staticmethod
    def _assert_quantile_stats(norm_stats: Any) -> None:
        for k, v in _tree.flatten_dict(norm_stats).items():
            if v.q01 is None or v.q99 is None:
                raise ValueError(
                    f"quantile stats must be provided if use_quantile_norm is True. Key {k} is missing q01 or q99."
                )

    def __post_init__(self):
        if self.norm_stats is not None and self.use_quantiles:
            self._assert_quantile_stats(self.norm_stats)

    def __call__(self, data: DataDict) -> DataDict:
        if self.norm_stats is None:
            return data

        return _tree.apply_tree(
            data,
            self.norm_stats,
            self._normalize_quantile if self.use_quantiles else self._normalize,
            strict=self.strict,
        )

    def _normalize(self, x, stats: NormStats):
        return ((x - stats.mean) / (stats.std + 1e-6)).astype(np.float32)

    def _normalize_quantile(self, x, stats: NormStats):
        assert stats.q01 is not None
        assert stats.q99 is not None
        return ((x - stats.q01) / (stats.q99 - stats.q01 + 1e-6) * 2.0 - 1.0).astype(np.float32)

@dataclasses.dataclass(frozen=True)
class Unnormalize(DataTransformFn):
    norm_stats: Any | None
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantiles: bool = False

    @staticmethod
    def _assert_quantile_stats(norm_stats: Any) -> None:
        for k, v in _tree.flatten_dict(norm_stats).items():
            if v.q01 is None or v.q99 is None:
                raise ValueError(
                    f"quantile stats must be provided if use_quantile_norm is True. Key {k} is missing q01 or q99."
                )

    def __post_init__(self):
        if self.norm_stats is not None and self.use_quantiles:
            self._assert_quantile_stats(self.norm_stats)

    def __call__(self, data: DataDict) -> DataDict:
        if self.norm_stats is None:
            return data

        # Make sure that all the keys in the norm stats are present in the data.
        return _tree.apply_tree(
            data,
            self.norm_stats,
            self._unnormalize_quantile if self.use_quantiles else self._unnormalize,
            strict=True,
        )

    def _unnormalize(self, x, stats: NormStats):
        return x * (stats.std + 1e-6) + stats.mean

    def _unnormalize_quantile(self, x, stats: NormStats):
        assert stats.q01 is not None
        assert stats.q99 is not None
        return (x + 1.0) / 2.0 * (stats.q99 - stats.q01 + 1e-6) + stats.q01

@dataclasses.dataclass(frozen=True)
class RDT2Normalize(DataTransformFn):
    normalizer: Any | None

    def __call__(self, data: DataDict) -> DataDict:

        if self.normalizer is None:
            raise ValueError("normalizer is required for RDTNormalize. Download from: http://ml.cs.tsinghua.edu.cn/~lingxuan/rdt2/umi_normalizer_wo_downsample_indentity_rot.pt")
        data["actions"] = self.normalizer["action"].normalize(data["actions"]).detach()

        return data

class RemoveStrings:

    def __call__(self, x: dict) -> dict:
        return {k: v for k, v in x.items() if not np.issubdtype(np.asarray(v).dtype, np.str_)}

@dataclasses.dataclass(frozen=True)
class RerangeGripper:
    current_open: float = 0.0
    current_close: float = 100.0
    target_open: float = 0.088
    target_close: float = 0.0

    def __call__(self, data: DataDict) -> DataDict:
        def linear_map(current_gripper):
            return (current_gripper - self.current_close) / (self.current_open - self.current_close + 1e-6) * (self.target_open - self.target_close) + self.target_close

        if "state" in data:
            state = data["state"].copy()
            state[..., 9] = linear_map(state[..., 9])
            state[..., 19] = linear_map(state[..., 19])
            data["state"] = state
        if "actions" in data:
            actions = data["actions"].copy()
            actions[..., 9] = linear_map(actions[..., 9])
            actions[..., 19] = linear_map(actions[..., 19])
            data["actions"] = actions
        return data