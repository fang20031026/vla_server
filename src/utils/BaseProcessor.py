import json
import logging
import pathlib
from dataclasses import dataclass
from typing import Any, Callable, Literal, Sequence
##############################################################################
# from src.utils.state_action_transform import StateActionTransform
##############################################################################

import numpy as np
import torch
from torchvision.transforms import v2 as T

from src.utils import normalize as _normalize
##############################################################################
from src.utils.state_action_transform import StateActionTransform as SegmentStateActionTransform
##############################################################################

NormStats = _normalize.NormStats
StatsBundle = dict[str, NormStats]
StatsMap = dict[str, StatsBundle]

@dataclass(frozen=True)
class _MaskSegment:
    start: int
    stop: int
    active: bool

    @property
    def length(self) -> int:
        return self.stop - self.start

    @property
    def slice(self) -> slice:
        return slice(self.start, self.stop)

@dataclass(frozen=True)
class _MaskInfo:
    bool_mask: np.ndarray
    segments: tuple[_MaskSegment, ...]
    total_dims: int

class StateActionTransform:
    """Legacy action/state transform (mask-based, axis-based).

    This transform is used by older checkpoints that do not provide `action_space`
    with per-segment `frame_ref` configs.

    It supports:
    - Coordinate frame conversion (base/torso/abstorso)
    - Delta vs absolute action conversion
    - SO3 pose transformations
    """

    TRANSLATION_DIM = 3
    ROTATION_SO3_DIM = 6
    POSE_DIM = 9
    IDENTITY_INDICES = (3, 7)

    def __init__(
        self,
        mode: Literal["delta_joints", "delta_so3", "absolute"],
        mask: tuple[int, ...] | None,
        *,
        state_axis: Literal["base", "torso", "self", "abstorso"] = "base",
        action_axis: Literal["self", "base", "torso"] = "self",
        action_valid_dim: dict[str, tuple[int, int]] | None = None,
    ) -> None:
        self.mode = mode
        self.state_axis = state_axis
        self.action_axis = action_axis
        self._action_valid_dim = action_valid_dim

        self._state_ref_slice = self._get_reference_slice(state_axis)
        self._action_ref_slice = self._get_reference_slice(action_axis)

        self._identity_pose_template = torch.zeros(self.POSE_DIM)
        self._identity_pose_template[list(self.IDENTITY_INDICES)] = 1.0

        self._mask_info = self._prepare_mask_info(mask) if mask else None

    def _prepare_mask_info(self, mask: tuple[int, ...]) -> _MaskInfo:
        bool_list = []
        segments = []
        start = 0

        for dim in mask:
            length = abs(dim)
            active = dim > 0
            bool_list.extend([active] * length)
            segments.append(_MaskSegment(start, start + length, active))
            start += length

        return _MaskInfo(
            bool_mask=np.array(bool_list, dtype=bool),
            segments=tuple(segments),
            total_dims=len(bool_list),
        )

    def _get_reference_slice(self, axis: str) -> slice | None:
        if axis in ("base", "self"):
            return None

        ref_key = "torso" if axis == "abstorso" else axis

        if not self._action_valid_dim or ref_key not in self._action_valid_dim:
            raise ValueError(
                f"action_valid_dim with '{ref_key}' key is required for axis '{axis}'."
            )
        return slice(*self._action_valid_dim[ref_key])

    def _create_reference_pose(self, state: torch.Tensor, ref_slice: slice | None) -> torch.Tensor:
        if ref_slice is not None:
            return state[ref_slice].clone()
        return self._identity_pose_template.to(state.device, state.dtype).clone()

    @staticmethod
    def _broadcast_to_target(reference: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        while reference.ndim < target.ndim:
            reference = reference.unsqueeze(-2)
        if reference.shape != target.shape:
            reference = reference.expand_as(target)
        return reference

    def apply_transforms(
        self,
        state: torch.Tensor,
        actions: torch.Tensor | None,
    ) -> None:
        if self._mask_info is None:
            return

        need_ref_poses = self.mode in ("delta_so3", "absolute")
        state_ref_pose = self._create_reference_pose(state, self._state_ref_slice) if need_ref_poses else None
        action_ref_pose = self._create_reference_pose(state, self._action_ref_slice) if need_ref_poses else None

        if self.mode == "absolute":
            if self._state_ref_slice is None and (actions is None or self._action_ref_slice is None):
                return

        for segment in self._mask_info.segments:
            if not segment.active:
                continue

            seg_slice = segment.slice
            state_segment = state[..., seg_slice]

            if segment.length == self.POSE_DIM and self.mode in ("delta_so3", "absolute"):
                if self.mode == "delta_so3" and actions is not None:
                    ref_pose = state_segment if self.action_axis == "self" else action_ref_pose
                    actions[..., seg_slice] = self._compute_delta_so3(
                        state_segment, actions[..., seg_slice], ref_pose
                    )
                    state[..., seg_slice] = self._transform_to_frame(state_segment, state_ref_pose)
                else:
                    state[..., seg_slice] = self._transform_to_frame(state_segment, state_ref_pose)
                    if actions is not None and self.action_axis != "self":
                        actions[..., seg_slice] = self._transform_to_frame(
                            actions[..., seg_slice], action_ref_pose
                        )
            elif self.mode == "delta_joints" and actions is not None:
                reference = self._broadcast_to_target(state_segment, actions[..., seg_slice])
                actions[..., seg_slice] = actions[..., seg_slice] - reference

        if self.state_axis == "abstorso" and self._state_ref_slice is not None:
            state[..., self._state_ref_slice] = state_ref_pose

    def _compute_delta_so3(
        self,
        state_pose: torch.Tensor,
        action_poses: torch.Tensor,
        ref_pose: torch.Tensor,
    ) -> torch.Tensor:
        state_trans = state_pose[:self.TRANSLATION_DIM]
        state_rot = self._so3_to_matrix(state_pose[self.TRANSLATION_DIM:])
        action_trans = action_poses[:, :self.TRANSLATION_DIM]
        action_rot = self._so3_to_matrix(action_poses[:, self.TRANSLATION_DIM:])
        ref_rot = self._so3_to_matrix(ref_pose[self.TRANSLATION_DIM:])

        delta_rot = action_rot @ state_rot.T
        delta_trans = action_trans - state_trans

        ref_rot_inv = ref_rot.T
        delta_rot = ref_rot_inv @ delta_rot @ ref_rot
        delta_trans = (ref_rot_inv @ delta_trans.T).T

        return torch.cat([delta_trans, self._matrix_to_so3(delta_rot)], dim=1)

    def _transform_to_frame(
        self,
        pose: torch.Tensor,
        frame_pose: torch.Tensor,
    ) -> torch.Tensor:
        pose_trans = pose[:self.TRANSLATION_DIM]
        pose_rot = self._so3_to_matrix(pose[self.TRANSLATION_DIM:])
        frame_trans = frame_pose[:self.TRANSLATION_DIM]
        frame_rot = self._so3_to_matrix(frame_pose[self.TRANSLATION_DIM:])

        frame_rot_inv = frame_rot.T
        trans_rot = frame_rot_inv @ pose_rot
        trans_trans = frame_rot_inv @ (pose_trans - frame_trans)

        return torch.cat([trans_trans, self._matrix_to_so3(trans_rot)])

    def restore_transforms(
        self,
        state: torch.Tensor,
        delta_actions: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if self.mode == "absolute" or delta_actions is None or self._mask_info is None:
            return delta_actions

        state = state.float()
        absolute_actions = delta_actions.float().clone()

        action_ref_pose = (
            self._create_reference_pose(state, self._action_ref_slice)
            if self.action_axis != "self" else None
        )

        for segment in self._mask_info.segments:
            if not segment.active:
                continue

            seg_slice = segment.slice
            state_segment = state[..., seg_slice]

            if self.mode == "delta_so3" and segment.length == self.POSE_DIM:
                ref_pose = action_ref_pose if action_ref_pose is not None else state_segment
                absolute_actions[..., seg_slice] = self._restore_so3(
                    state_segment, absolute_actions[..., seg_slice], ref_pose
                )
            else:
                reference = self._broadcast_to_target(state_segment, absolute_actions[..., seg_slice])
                absolute_actions[..., seg_slice] = absolute_actions[..., seg_slice] + reference

        return absolute_actions

    def _restore_so3(
        self,
        state_pose: torch.Tensor,
        delta_poses: torch.Tensor,
        ref_pose: torch.Tensor,
    ) -> torch.Tensor:
        state_trans = state_pose[:self.TRANSLATION_DIM]
        delta_trans = delta_poses[:, :self.TRANSLATION_DIM]
        state_rot = self._so3_to_matrix(state_pose[self.TRANSLATION_DIM:])
        delta_rot = self._so3_to_matrix(delta_poses[:, self.TRANSLATION_DIM:])
        ref_rot = self._so3_to_matrix(ref_pose[self.TRANSLATION_DIM:])

        delta_rot_world = torch.einsum(
            "ij,bjk,kl->bil", ref_rot, delta_rot, ref_rot.T
        )
        restored_rot = delta_rot_world @ state_rot
        restored_trans = (ref_rot @ delta_trans.mT).mT + state_trans

        return torch.cat([restored_trans, self._matrix_to_so3(restored_rot)], dim=1)

    @staticmethod
    def _so3_to_matrix(so3: torch.Tensor) -> torch.Tensor:
        eps = 1e-8
        r1 = so3[..., :3]
        r2 = so3[..., 3:6]

        r1_norm = torch.linalg.norm(r1, dim=-1, keepdim=True)
        v1 = r1 / torch.clamp(r1_norm, min=eps)

        v2 = r2 - torch.sum(r2 * v1, dim=-1, keepdim=True) * v1
        v2_norm = torch.linalg.norm(v2, dim=-1, keepdim=True)
        v2 = v2 / torch.clamp(v2_norm, min=eps)

        v3 = torch.cross(v1, v2, dim=-1)
        v3_norm = torch.linalg.norm(v3, dim=-1, keepdim=True)
        v3 = v3 / torch.clamp(v3_norm, min=eps)

        return torch.stack([v1, v2, v3], dim=-2)

    @staticmethod
    def _matrix_to_so3(matrix: torch.Tensor) -> torch.Tensor:
        return matrix[..., :2, :].reshape(*matrix.shape[:-2], StateActionTransform.ROTATION_SO3_DIM)

class BaseProcessor:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def generate_mock_observation(self) -> dict[str, Any]:
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement generate_mock_observation()"
        )

    def _load_advantage_threshold(
        self,
        advantage_use: bool,
        normalization_base_path: str,
        advantage_threshold_ratio: dict[str, int],
    ) -> dict[str, float]:
        """Load advantage threshold from advantage_statistics.json based on threshold ratio.

        Args:
            advantage_use: Whether to use advantage-based filtering
            normalization_base_path: Base path where advantage_statistics.json is located
            advantage_threshold_ratio: Dict mapping dataset_name to percentile (0-100)
        """
        if not advantage_use:
            return {}
        if not normalization_base_path:
            raise ValueError("normalization_base_path is required to load advantage threshold")
        if not advantage_threshold_ratio:
            raise ValueError("advantage_threshold_ratio must be provided when advantage_use is True")

        advantage_stats_path = pathlib.Path(normalization_base_path) / "advantage_statistics.json"
        if not advantage_stats_path.exists():
            raise FileNotFoundError(
                f"Advantage statistics not found at: {advantage_stats_path}. "
                "Please run `tools/compute_advantages.py` first to generate the statistics."
            )

        with open(advantage_stats_path, 'r') as f:
            advantage_stats = json.load(f)

        advantage_thresholds = {}
        for dataset_name, percentile in advantage_threshold_ratio.items():
            if dataset_name not in advantage_stats:
                raise KeyError(
                    f"Dataset '{dataset_name}' not found in advantage statistics. "
                    f"Available datasets: {list(advantage_stats.keys())}"
                )

            percentiles = advantage_stats[dataset_name].get("percentiles", {})
            percentile_key = str(percentile)
            if percentile_key not in percentiles:
                raise ValueError(
                    f"Percentile {percentile} not available for dataset '{dataset_name}'. "
                    f"Available percentiles: {sorted([int(k) for k in percentiles.keys()])}"
                )

            advantage_thresholds[dataset_name] = float(percentiles[percentile_key])
            logging.info(
                f"Loaded advantage threshold for '{dataset_name}': "
                f"{advantage_thresholds[dataset_name]:.6f} (percentile {percentile})"
            )

        return advantage_thresholds

    def _load_normalization_stats(
        self,
        normalization_mode: str,
        normalization_base_path: str,
    ) -> dict[str, NormStats]:
        if normalization_mode == "none":
            return None
        
        base_path = pathlib.Path(normalization_base_path)
        if not base_path.exists():
            raise FileNotFoundError(f"Normalization base path not found: {base_path}")

        normalization_stats: dict[str, dict[str, NormStats]] = {}

        datasets_norm = sorted(
            (d / "norm_stats.json")
            for d in base_path.iterdir()
            if d.is_dir() and (d / "norm_stats.json").exists()
        )

        if not datasets_norm:
            raise FileNotFoundError(
                f"Normalization stats not found at: {base_path}, "
                "please run `tools/compute_norm_stats.py --config-path=<your-config-path>` "
                "to compute the normalization stats."
            )

        for stats_path in datasets_norm:
            key = stats_path.parent.name  # dataset folder name
            raw_stats = _normalize.deserialize_json(stats_path.read_text())
            normalization_stats[key] = self._sanitize_norm_stats(raw_stats)

        return normalization_stats

    def _sanitize_norm_stats(self, stats_map: dict[str, NormStats]) -> dict[str, NormStats]:
        """Sanitize normalization statistics to avoid division by zero."""
        sanitized: dict[str, NormStats] = {}
        eps = 1e-4

        for key, stats in stats_map.items():
            std = stats.std.astype(np.float32)
            std = np.where(std == 0.0, eps, std)

            q01 = stats.q01.astype(np.float32) if stats.q01 is not None else None
            q99 = stats.q99.astype(np.float32) if stats.q99 is not None else None
            if q01 is not None and q99 is not None:
                scale = q99 - q01
                q99 = np.where(scale == 0.0, q01 + eps, q99)

            sanitized[key] = NormStats(
                mean=stats.mean.astype(np.float32),
                std=std,
                min=stats.min.astype(np.float32) if stats.min is not None else None,
                max=stats.max.astype(np.float32) if stats.max is not None else None,
                q01=q01,
                q99=q99,
                count=stats.count,
            )
        return sanitized
    
    def _normalize(self, x: torch.Tensor, stats: NormStats, mode: Literal["mean_std", "quantile"]) -> torch.Tensor:
        """Normalize a single sample tensor."""
        x = x.float()
        if mode == "mean_std":
            mean = torch.from_numpy(stats.mean).float()
            std = torch.from_numpy(stats.std).float()
            return (x - mean) / std

        assert stats.q01 is not None and stats.q99 is not None
        q01 = torch.from_numpy(stats.q01).float()
        q99 = torch.from_numpy(stats.q99).float()
        scale = torch.where(q99 - q01 == 0.0, 1e-6, q99 - q01)
        x_norm = ((x - q01) / scale) * 2.0 - 1.0
        return torch.clamp(x_norm, -1.1, 1.1)

    def _unnormalize(self, x: torch.Tensor, stats: NormStats, mode: Literal["mean_std", "quantile"]) -> torch.Tensor:
        """Unnormalize a single sample tensor."""
        x = x.float()
        if mode == "mean_std":
            mean = torch.from_numpy(stats.mean).float()
            std = torch.from_numpy(stats.std).float()
            return x * std + mean

        assert stats.q01 is not None and stats.q99 is not None
        q01 = torch.from_numpy(stats.q01).float()
        q99 = torch.from_numpy(stats.q99).float()
        return ((x + 1.0) / 2.0) * (q99 - q01) + q01

    def compute_state_actions_normalization(self, instances: Sequence[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute batched state and actions for normalization."""
        state_key = self.key_mapping["state"]
        actions_key = self.key_mapping["actions"]
        state_batch = np.stack([inst[state_key] for inst in instances], axis=0).astype(np.float32, copy=False)
        actions_batch = np.stack([inst[actions_key] for inst in instances], axis=0).astype(np.float32, copy=False)
        episode_length_batch = np.stack([inst["episode_length"] for inst in instances], axis=0).astype(np.float32, copy=False)
        return state_batch, actions_batch, episode_length_batch[..., None]

    # ========== Per-Sample Transform Composition Framework ==========
    def build_input_transforms(self) -> Callable | None:
        """Build the input transform pipeline for training samples."""
        return None

    def build_output_transforms(self) -> Callable | None:
        """Build the output transform pipeline for model predictions."""
        return None

    def build_eval_transforms(self) -> Callable | None:
        """Build the transform pipeline for evaluation/inference samples."""
        return None
        
    @staticmethod
    def compose_transforms(transforms: list[Callable]) -> Callable:
        """Compose multiple transforms into a single transform function."""
        def composed_transform(sample: dict[str, Any]) -> dict[str, Any]:
            for transform in transforms:
                sample = transform(sample)
            return sample
        return composed_transform

    @staticmethod
    def create_default_prompt_transform(
        default_prompts: dict[str, str],
        prompt_key: str = "prompt",
    ) -> Callable:
        """Create a transform that replaces sample prompts with default prompts based on dataset_name.

        Args:
            default_prompts: Dict mapping dataset_name to default prompt string
            prompt_key: Key name for prompt in the sample dict
        """
        def default_prompt_transform(sample: dict[str, Any]) -> dict[str, Any]:
            dataset_name = sample.get("dataset_name")
            if dataset_name is not None and dataset_name in default_prompts:
                sample[prompt_key] = default_prompts[dataset_name]
            return sample

        return default_prompt_transform

    @staticmethod
    def create_image_transform(
        images_mapping: dict[str, str],
        image_resolution: dict[str, tuple[int, int]],
        image_augmentation: dict[str, dict[str, Any]],
        phase: Literal["train", "eval"],
        rescale_to_minus_one_one: bool = False,
    ) -> Callable:
        """Create image transform function for per-sample processing.

        Args:
            images_mapping: Mapping from canonical camera names to dataset keys
            image_resolution: Target resolution for each camera
            image_augmentation: Augmentation config for each camera
            phase: "train" or "eval"
            rescale_to_minus_one_one: If True, rescale from [0, 1] to [-1, 1]
        """
        is_train = phase == "train"
        transforms_dict = {}

        for canonical_key, dataset_key in images_mapping.items():
            target_h, target_w = image_resolution.get(canonical_key, (224, 224))

            transform_list = [
                T.ToImage(),
                T.ToDtype(torch.float32, scale=True),
            ]

            def make_resize_with_pad(th: int, tw: int) -> Callable:
                def resize_with_pad(img: torch.Tensor) -> torch.Tensor:
                    _, H, W = img.shape
                    scale = min(th / H, tw / W)
                    new_h, new_w = int(H * scale), int(W * scale)
                    img_resized = T.Resize(size=(new_h, new_w), antialias=True)(img)
                    pad_h, pad_w = th - new_h, tw - new_w
                    padding = [pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2]
                    return T.Pad(padding=padding, fill=0.0)(img_resized)
                return resize_with_pad

            transform_list.append(T.Lambda(make_resize_with_pad(target_h, target_w)))

            if is_train and canonical_key in image_augmentation:
                aug_config = image_augmentation[canonical_key]

                if "random_resized_crop" in aug_config:
                    crop_cfg = aug_config["random_resized_crop"]
                    transform_list.append(T.RandomResizedCrop(
                        size=(target_h, target_w),
                        scale=tuple(crop_cfg.get("scale", [0.95, 0.95])),
                        ratio=tuple(crop_cfg.get("ratio", [1.0, 1.0])),
                    ))

                if "rotation" in aug_config:
                    rot_cfg = aug_config["rotation"]
                    transform_list.append(T.RandomRotation(
                        degrees=tuple(rot_cfg.get("degrees", [-5.0, 5.0])),
                        fill=rot_cfg.get("fill", 0.0),
                    ))

                if "color_jitter" in aug_config:
                    jitter_cfg = aug_config["color_jitter"]
                    transform_list.append(T.ColorJitter(
                        brightness=tuple(jitter_cfg.get("brightness", [0.7, 1.3])),
                        contrast=tuple(jitter_cfg.get("contrast", [0.6, 1.4])),
                        saturation=tuple(jitter_cfg.get("saturation", [0.5, 1.5])),
                        hue=jitter_cfg.get("hue", 0.0),
                    ))

            if rescale_to_minus_one_one:
                transform_list.append(T.Lambda(lambda x: torch.clamp(x, 0.0, 1.0) * 2.0 - 1.0))
            else:
                transform_list.append(T.Lambda(lambda x: torch.clamp(x, 0.0, 1.0)))

            transforms_dict[dataset_key] = T.Compose(transform_list)

        dataset_keys = list(transforms_dict.keys())
        reverse_mapping = {v: k for k, v in images_mapping.items()}

        def image_transform(sample: dict[str, Any]) -> dict[str, Any]:
            """Apply image transforms to all images in sample dict."""
            for dataset_key in dataset_keys:
                mask_key = f"{dataset_key}_mask"

                if dataset_key not in sample:
                    canonical_key = reverse_mapping.get(dataset_key, "default")
                    target_h, target_w = image_resolution.get(canonical_key, (224, 224))
                    placeholder = torch.zeros((3, target_h, target_w), dtype=torch.float32)
                    if rescale_to_minus_one_one:
                        placeholder = placeholder * 2.0 - 1.0
                    sample[dataset_key] = placeholder
                    sample[mask_key] = torch.tensor(False, dtype=torch.bool)
                    continue

                img = sample[dataset_key]
                transform = transforms_dict[dataset_key]

                if isinstance(img, np.ndarray):
                    img = torch.from_numpy(img.copy())

                if img.ndim == 4:
                    num_frames = img.shape[0]
                    sample[dataset_key] = torch.stack([transform(img[i]) for i in range(num_frames)], dim=0)
                else:
                    sample[dataset_key] = transform(img)

                sample[mask_key] = torch.tensor(True, dtype=torch.bool)

            return sample

        return image_transform

    @staticmethod
    def create_select_pad_transform(
        field_keys: list[str],
        action_valid_dim: dict[str, tuple[int, int]],
        action_max_dim: int,
    ) -> Callable:
        """Create field selection and padding transform for per-sample processing.

        Args:
            field_keys: List of field keys to apply selection and padding
            action_valid_dim: Valid action dimension ranges per body part
            action_max_dim: Maximum action dimension after padding
        """
        valid_ranges = list(action_valid_dim.values())
        selected_dim = sum(end - start for start, end in valid_ranges)

        if selected_dim > action_max_dim:
            raise ValueError(f"Selected dimension {selected_dim} exceeds action_max_dim={action_max_dim}.")

        def select_and_pad_transform(sample: dict[str, Any]) -> dict[str, Any]:
            """Select and pad valid dimensions for specified fields in a single sample."""
            for key in field_keys:
                if key not in sample or sample[key] is None:
                    continue
                data = sample[key]

                if isinstance(data, np.ndarray):
                    data = torch.from_numpy(data.copy()).float()

                data_dim = data.shape[-1]
                for start, end in valid_ranges:
                    if end > data_dim:
                        raise ValueError(f"action_valid_dim range ({start}, {end}) exceeds data dimension {data_dim}.")

                output_shape = (*data.shape[:-1], action_max_dim)
                output = torch.zeros(output_shape, dtype=torch.float32)

                offset = 0
                for start, end in valid_ranges:
                    segment_len = end - start
                    output[..., offset:offset + segment_len] = data[..., start:end]
                    offset += segment_len

                sample[key] = output

            return sample

        return select_and_pad_transform

    @staticmethod
    # def create_action_transform(
    #     mode: Literal["apply", "restore"],
    #     state_key: str,
    #     actions_key: str | None,
    #     action_mode: Literal["delta_so3", "delta_joints", "absolute"],
    #     action_delta_mask: tuple[int, ...] | None,
    #     state_axis: Literal["base", "torso", "abstorso"],
    #     action_axis: Literal["self", "base", "torso"],
    #     action_valid_dim: dict[str, tuple[int, int]] | None = None,
    # ) -> Callable:
    ##############################################################################    
    def create_action_transform(
        mode: Literal["apply", "restore"],
        state_key: str,
        actions_key: str | None,
        *,
        action_mode: Literal["delta_so3", "delta_joints", "absolute"] | None = None,
        action_delta_mask: tuple[int, ...] | None = None,
        state_axis: Literal["base", "torso", "self", "abstorso"] = "base",
        action_axis: Literal["self", "base", "torso"] = "self",
        action_valid_dim: dict[str, tuple[int, int]] | None = None,
        state_source_config: dict[str, dict] | None = None,
        action_source_config: dict[str, dict] | None = None,
        target_config: dict[str, tuple[int, int]] | None = None,
    ) -> Callable:
    ##############################################################################
        """Create a transform that applies action mode transformation or restores actions.

        Args:
            mode: "apply" for forward transform, "restore" for inverse transform
            state_key: Key name for state in the sample dict
            actions_key: Key name for actions in the sample dict
            action_mode: Action mode (delta_so3, delta_joints, or absolute)
            action_delta_mask: Mask for delta actions
            state_axis: State axis reference frame (base, torso, or abstorso)
            action_axis: Action axis reference frame (self, base, or torso)
            action_valid_dim: Dictionary mapping body part names to (start, end) indices
        """
        if state_source_config is not None and action_source_config is not None:
            action_transform = SegmentStateActionTransform(
                state_source_config,
                action_source_config,
            )
        else:
            if action_mode is None:
                raise TypeError(
                    "create_action_transform requires either frame-ref configs "
                    "(`state_source_config` + `action_source_config`) or legacy configs "
                    "(`action_mode` + `action_delta_mask` + axes)."
                )
            action_transform = StateActionTransform(
                action_mode,
                action_delta_mask,
                state_axis=state_axis,
                action_axis=action_axis,
                action_valid_dim=action_valid_dim,
            )

        def action_transform_fn(sample: dict[str, Any]) -> dict[str, Any]:
            state = sample.get(state_key)
            actions = sample.get(actions_key) if actions_key else None
            if state is None and actions is None:
                return sample

            if state is not None and isinstance(state, np.ndarray):
                state = torch.from_numpy(state).float()
            if actions is not None and isinstance(actions, np.ndarray):
                actions = torch.from_numpy(actions).float()

            if mode == "apply":
                action_transform.apply_transforms(state, actions)
                if state is not None:
                    sample[state_key] = state
                if actions is not None:
                    sample[actions_key] = actions
            else:
                restored_actions = action_transform.restore_transforms(state, actions)
                if restored_actions is not None:
                    sample[actions_key] = restored_actions

            return sample

        return action_transform_fn

    def _get_stats_bundle(
        self,
        sample: dict[str, Any],
        normalization_stats: StatsMap,
        normalization_stats_share: bool,
    ) -> StatsBundle:
        """Get stats bundle for a sample based on sharing configuration."""
        if normalization_stats_share:
            return normalization_stats.get("share_norm")

        sample_dataset = sample.get("dataset_name")
        if sample_dataset is None:
            raise KeyError("Missing `dataset_name` in sample; unable to select normalization stats.")
        stats_bundle = normalization_stats.get(sample_dataset)
        if stats_bundle is None:
            raise KeyError(f"Normalization stats for dataset `{sample_dataset}` not found.")
        return stats_bundle

    def create_normalize_transform(
        self,
        field_mapping: dict[str, str],
        normalization_stats: StatsMap | None = None,
        normalization_stats_share: bool = True,
        mode: Literal["mean_std", "quantile", "none"] = "quantile",
    ) -> Callable:
        """Create a normalization transform for single samples.

        Args:
            field_mapping: Dict mapping norm_stats_key -> dataset_key
            normalization_stats: StatsMap from load_normalization_stats
            normalization_stats_share: Whether to use shared normalization stats
            mode: Normalization mode
        """
        def normalize_transform(sample: dict[str, Any]) -> dict[str, Any]:
            if mode == "none" or normalization_stats is None:
                return sample

            stats_bundle = self._get_stats_bundle(sample, normalization_stats, normalization_stats_share)

            for stats_key, dataset_key in field_mapping.items():
                if dataset_key not in sample or sample[dataset_key] is None:
                    continue

                data = sample[dataset_key]
                if isinstance(data, np.ndarray):
                    data = torch.from_numpy(data).float()

                stats = stats_bundle.get(stats_key)
                if stats is None:
                    raise KeyError(f"Normalization stats for field `{stats_key}` not found.")

                sample[dataset_key] = self._normalize(data, stats, mode)

            return sample

        return normalize_transform

    def create_unnormalize_transform(
        self,
        field_mapping: dict[str, str],
        normalization_stats: StatsMap | None = None,
        normalization_stats_share: bool = True,
        mode: Literal["mean_std", "quantile", "none"] = "quantile",
    ) -> Callable:
        """Create an unnormalization transform for single samples.

        Args:
            field_mapping: Dict mapping norm_stats_key -> dataset_key
            normalization_stats: StatsMap from load_normalization_stats
            normalization_stats_share: Whether to use shared normalization stats
            mode: Normalization mode
        """
        def unnormalize_transform(sample: dict[str, Any]) -> dict[str, Any]:
            if mode == "none" or normalization_stats is None:
                return sample

            stats_bundle = self._get_stats_bundle(sample, normalization_stats, normalization_stats_share)

            for stats_key, dataset_key in field_mapping.items():
                if dataset_key not in sample or sample[dataset_key] is None:
                    continue

                data = sample[dataset_key]
                if isinstance(data, np.ndarray):
                    data = torch.from_numpy(data).float()

                stats = stats_bundle.get(stats_key)
                if stats is None:
                    raise KeyError(f"Normalization stats for field `{stats_key}` not found.")

                sample[dataset_key] = self._unnormalize(data, stats, mode)

            return sample

        return unnormalize_transform

    def create_advantage_prefix_transform(
        self,
        advantage_use: bool,
        advantage_threshold: dict[str, float],
        advantage_dropout: float,
        phase: Literal["train", "eval"],
    ) -> Callable:
        """Create transform to add advantage-based prefix to prompt.

        Args:
            advantage_use: Whether to use advantage-based filtering
            advantage_threshold: Dict mapping dataset_name to threshold value
            advantage_dropout: Probability of dropping advantage prefix during training
            phase: Training or evaluation phase
        """
        def get_advantage_prefix(sample: dict[str, Any]) -> str:
            if phase == "eval":
                return "positive"
            if "advantage" not in sample or torch.rand(1).item() <= advantage_dropout:
                return ""

            dataset_name = sample.get("dataset_name")
            threshold = advantage_threshold[dataset_name]
            advantage_value = sample["advantage"]
            if torch.is_tensor(advantage_value):
                advantage_value = advantage_value.item()
            return "positive" if float(advantage_value) >= threshold else "negative"

        def advantage_prefix_transform(sample: dict[str, Any]) -> dict[str, Any]:
            if not advantage_use:
                return sample
            sample["advantage_prefix"] = get_advantage_prefix(sample)
            return sample

        return advantage_prefix_transform

    def create_remove_padding_transform(
        self,
        field_keys: list[str],
        action_valid_dim: dict[str, tuple[int, int]],
    ) -> Callable:
        """Create a transform to remove padding dimensions from tensor fields.

        Args:
            field_keys: List of field keys to remove padding from
            action_valid_dim: Dictionary mapping body part names to (start, end) indices
        """
        valid_dim = sum(max(0, end - start) for start, end in action_valid_dim.values())

        def remove_padding_transform(sample: dict[str, Any]) -> dict[str, Any]:
            for field_key in field_keys:
                if field_key in sample and sample[field_key] is not None:
                    field = sample[field_key]
                    if valid_dim < field.shape[-1]:
                        sample[field_key] = field[..., :valid_dim]
            return sample

        return remove_padding_transform
