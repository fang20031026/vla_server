import math
import json
import logging
import pathlib
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F
from typing import Tuple, Any, List, TypeAlias, Sequence, Dict, Literal, Optional, Callable
from torchvision.transforms import v2 as T
from PIL import Image

from vla.utils import normalize as _normalize

NormStats: TypeAlias = _normalize.NormStats
StatsBundle: TypeAlias = Dict[str, NormStats]
StatsMap: TypeAlias = Dict[str, StatsBundle]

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

_DEFAULT_KEY_MAPPING: dict = {
    "images": {
        "head": "cam_high",
        "left_wrist": "cam_left_wrist",
        "right_wrist": "cam_right_wrist",
    },
    "state": "state",
    "actions": "actions",
    "prompt": "prompt"
}


_DEFAULT_VALID_ACTION: dict[str, (int, int)] = {
    "torso": (0, 9),
    "left_arm": (9, 18),
    "left_gripper": (18, 19),
    "right_arm": (19, 28),
    "right_gripper": (28, 29),
    "head": (29, 31),
}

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
    """Helper that applies configurable action/state transforms in-place."""

    def __init__(
        self,
        mode: Literal["delta_joints", "delta_so3", "absolute"],
        mask: tuple[int, ...] | None,
        *,
        state_axis: Literal["base", "torso"] = "base",
        action_axis: Literal["self", "state"] = "self",
    ) -> None:
        if mode not in {"delta_joints", "delta_so3", "absolute"}:
            raise ValueError(f"Unsupported transform mode: {mode}, expected one of {'delta_joints', 'delta_so3', 'absolute'}")
        if state_axis not in {"base", "torso"}:
            raise ValueError(f"Unsupported state axis: {state_axis}, expected one of {'base', 'torso'}")
        if action_axis not in {"self", "state"}:
            raise ValueError(f"Unsupported action axis: {action_axis}, expected one of {'self', 'state'}")

        self.mode = mode
        self.state_axis = state_axis
        self.action_axis = action_axis

        if mode == "absolute":
            self._mask_info = None
            return

        if mask is None:
            raise ValueError("delta_action_mask must be provided when action_mode requires delta conversion.")

        self._mask_info = self._prepare_mask_info(mask)

    def apply(
        self,
        state_batch: np.ndarray | None,
        actions_batch: np.ndarray | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        if self.mode == "absolute" or actions_batch is None:
            return state_batch, actions_batch

        if state_batch is None:
            raise ValueError("State batch is required to apply delta action transforms.")

        state_batch = np.asarray(state_batch, dtype=np.float32, copy=False)
        actions_batch = np.asarray(actions_batch, dtype=np.float32, copy=False)

        # state_batch, actions_batch = self._convert_coordinate_frames(state_batch, actions_batch, inverse=False)

        self._apply_delta_batch(
            state_batch,
            actions_batch,
            self._mask_info,
            mode=self.mode,
            axis=self.action_axis,
        )
        
        # TODO: add coordinate frame conversion
        #state_batch, actions_batch = self._convert_coordinate_frames(state_batch, actions_batch, inverse=False)

        return state_batch, actions_batch

    def restore(
        self,
        state_batch: np.ndarray | None,
        delta_actions_batch: np.ndarray | None,
    ) -> np.ndarray | None:
        if self.mode == "absolute" or delta_actions_batch is None:
            return delta_actions_batch

        if state_batch is None:
            raise ValueError("State batch is required to restore delta action transforms.")

        state_batch = np.asarray(state_batch, dtype=np.float32, copy=False)
        delta_actions_batch = np.asarray(delta_actions_batch, dtype=np.float32, copy=False)

        state_converted, _ = self._convert_coordinate_frames(state_batch, None, inverse=False)

        if self._mask_info is None:
            return delta_actions_batch

        delta_converted = np.asarray(delta_actions_batch, dtype=np.float32, copy=False)
        absolute_actions = np.asarray(delta_converted, dtype=np.float32, copy=True)

        for segment in self._mask_info.segments:
            if not segment.active:
                continue
            seg_slice = segment.slice

            if self.mode == "delta_so3" and segment.length == 9:
                state_segment = state_converted[..., seg_slice]
                delta_segment = delta_converted[..., seg_slice]
                restored_segment = self._restore_delta_so3_block(
                    state_segment,
                    delta_segment,
                    axis=self.action_axis,
                )
                absolute_actions[..., seg_slice] = restored_segment
            else:
                reference = np.asarray(state_converted[..., seg_slice], dtype=np.float32, copy=False)
                target = absolute_actions[..., seg_slice]
                while reference.ndim < target.ndim:
                    reference = reference[..., np.newaxis, :]
                if reference.shape != target.shape:
                    reference = np.broadcast_to(reference, target.shape)
                absolute_actions[..., seg_slice] = delta_converted[..., seg_slice] + reference

        _, absolute_actions_converted = self._convert_coordinate_frames(state_batch, absolute_actions, inverse=True)
        return absolute_actions_converted

    # --- mask helpers ---
    def _prepare_mask_info(self, mask: tuple[int, ...]) -> _MaskInfo:
        result: list[bool] = []
        for dim in mask:
            if dim > 0:
                result.extend([True] * dim)
            elif dim < 0:
                result.extend([False] * (-dim))
        bool_mask = np.array(result, dtype=bool)
        segments: list[_MaskSegment] = []
        start = 0
        for value in mask:
            length = abs(value)
            stop = start + length
            segments.append(_MaskSegment(start, stop, value > 0))
            start = stop
        return _MaskInfo(bool_mask=bool_mask, segments=tuple(segments), total_dims=bool_mask.shape[0])

    # --- delta action transforms ---
    def _apply_delta_batch(
        self,
        state_batch: np.ndarray,
        actions_batch: np.ndarray,
        mask_info: _MaskInfo,
        *,
        mode: Literal["delta_joints", "delta_so3"],
        axis: Literal["self", "state"],
    ) -> None:
        for segment in mask_info.segments:
            if not segment.active:
                continue
            seg_slice = segment.slice
            if mode == "delta_so3" and segment.length == 9:
                state_segment = np.asarray(state_batch[..., seg_slice], dtype=np.float32, copy=False)
                actions_segment = np.asarray(actions_batch[..., seg_slice], dtype=np.float32, copy=False)
                delta_segment = self._compute_delta_so3_block(
                    state_segment,
                    actions_segment,
                    axis=axis,
                )
                actions_batch[..., seg_slice] = delta_segment
            else:
                active_state = state_batch[..., seg_slice]
                reference = np.asarray(active_state, dtype=np.float32, copy=False)
                while reference.ndim < actions_batch[..., seg_slice].ndim:
                    reference = reference[..., np.newaxis, :]
                if reference.shape != actions_batch[..., seg_slice].shape:
                    reference = np.broadcast_to(reference, actions_batch[..., seg_slice].shape)
                actions_batch[..., seg_slice] -= reference

    def _compute_delta_so3_block(
        self,
        state_block: np.ndarray,
        actions_block: np.ndarray,
        *,
        axis: Literal["self", "state"],
    ) -> np.ndarray:
        state_aligned = np.asarray(state_block, dtype=np.float32, copy=False)
        if state_aligned.shape != actions_block.shape:
            while state_aligned.ndim < actions_block.ndim:
                state_aligned = state_aligned[..., np.newaxis, :]
            if state_aligned.shape != actions_block.shape:
                state_aligned = np.broadcast_to(state_aligned, actions_block.shape)
        original_shape = actions_block.shape
        state_flat = state_aligned.reshape(-1, 9)
        actions_flat = actions_block.reshape(-1, 9)

        T1 = state_flat[:, :3]
        R1 = self._so3_to_matrix_batch(state_flat[:, 3:])
        T2 = actions_flat[:, :3]
        R2 = self._so3_to_matrix_batch(actions_flat[:, 3:])

        if axis == "self":
            R1_T = np.transpose(R1, (0, 2, 1))
            Rd = np.einsum("nij,njk->nik", R1_T, R2)
            Td = np.einsum("nij,nj->ni", R1_T, (T2 - T1))
        else:  # state frame
            R1_T = np.transpose(R1, (0, 2, 1))
            Rd = np.einsum("nij,njk->nik", R2, R1_T)
            Td = T2 - T1

        delta_so3 = self._matrix_to_so3_batch(Rd)
        delta = np.concatenate([Td, delta_so3], axis=1).reshape(original_shape)
        return delta.astype(np.float32)

    def _restore_delta_so3_block(
        self,
        state_block: np.ndarray,
        delta_block: np.ndarray,
        *,
        axis: Literal["self", "state"],
    ) -> np.ndarray:
        state_aligned = np.asarray(state_block, dtype=np.float32, copy=False)
        delta_aligned = np.asarray(delta_block, dtype=np.float32, copy=False)

        if state_aligned.shape != delta_aligned.shape:
            while state_aligned.ndim < delta_aligned.ndim:
                state_aligned = state_aligned[..., np.newaxis, :]
            if state_aligned.shape != delta_aligned.shape:
                state_aligned = np.broadcast_to(state_aligned, delta_aligned.shape)

        original_shape = delta_aligned.shape
        state_flat = state_aligned.reshape(-1, 9)
        delta_flat = delta_aligned.reshape(-1, 9)

        T1 = state_flat[:, :3]
        R1 = self._so3_to_matrix_batch(state_flat[:, 3:])
        Td = delta_flat[:, :3]
        Rd = self._so3_to_matrix_batch(delta_flat[:, 3:])

        if axis == "self":
            R2 = np.einsum("nij,njk->nik", R1, Rd)
            T2 = np.einsum("nij,nj->ni", R1, Td) + T1
        else:
            R2 = np.einsum("nij,njk->nik", Rd, R1)
            T2 = Td + T1

        restored_so3 = self._matrix_to_so3_batch(R2)
        restored = np.concatenate([T2, restored_so3], axis=1).reshape(original_shape)
        return restored.astype(np.float32)

    @staticmethod
    def _so3_to_matrix_batch(so3: np.ndarray) -> np.ndarray:
        so3 = np.asarray(so3, dtype=np.float32).reshape(-1, 2, 3)
        eps = 1e-8
        r1 = so3[:, 0]
        r2 = so3[:, 1]
        r1_norm = np.linalg.norm(r1, axis=1, keepdims=True)
        r2_norm = np.linalg.norm(r2, axis=1, keepdims=True)
        r1_unit = r1 / np.maximum(r1_norm, eps)
        r2_unit = r2 / np.maximum(r2_norm, eps)
        r3 = np.cross(r1_unit, r2_unit)
        r3_norm = np.linalg.norm(r3, axis=1, keepdims=True)
        r3_unit = r3 / np.maximum(r3_norm, eps)
        matrix = np.stack((r1_unit, r2_unit, r3_unit), axis=1)
        return matrix

    @staticmethod
    def _matrix_to_so3_batch(matrix: np.ndarray) -> np.ndarray:
        matrix = np.asarray(matrix, dtype=np.float32).reshape(-1, 3, 3)
        return matrix[:, :2, :].reshape(-1, 6)

    def _convert_coordinate_frames(
        self,
        state_batch: np.ndarray,
        actions_batch: np.ndarray,
        *,
        inverse: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.state_axis == "base":
            return state_batch, actions_batch
        elif self.state_axis == "torso": #TODO: implement torso coordinate transforms
            raise ValueError(f"Torso coordinate transforms are not supported yet.")



class BaseProcessor:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        super().__init__()

    @classmethod
    def create_image_transforms_for_dataset(
        cls,
        image_resolution: Dict[str, Tuple[int, int]],
        image_augmentation: Dict[str, Dict[str, Any]],
        phase: Literal["train", "eval"],
        key_mapping: Dict[str, Any],
    ) -> Callable:
        """
        Create image_transforms wrapper function for LeRobotDataset.

        This function returns a callable used to process images in parallel in DataLoader workers.
        Supports per-camera configuration (different resolutions and augmentations).

        Args:
            image_resolution: Target resolution for each camera, e.g. {"head": (224, 224), "left_wrist": (224, 224)}
            image_augmentation: Augmentation config for each camera
            phase: "train" or "eval", controls whether to apply augmentation
            key_mapping: processor's key_mapping, containing images field

        Returns:
            A function transform_fn(item: dict) -> dict that applies transforms to all images in item
            Returned images are in format torch.Tensor (C, H, W) in [0, 1]
        """
        # Get images key mapping
        images_mapping = dict(key_mapping.get("images", _DEFAULT_KEY_MAPPING["images"]))

        # Create transform pipeline for each camera
        transforms_dict = {}

        for canonical_key, dataset_key in images_mapping.items():
            target_size = image_resolution.get(canonical_key, (224, 224))
            target_h, target_w = target_size

            transform_list = []

            # 1. Convert to tensor and normalize (handles various input formats)
            transform_list.append(T.Compose([
                T.ToImage(),
                T.ToDtype(torch.float32, scale=True),
            ]))

            # 2. Resize with padding (maintain aspect ratio)
            def create_resize_with_pad(th, tw):
                def resize_with_pad(img):
                    """Resize image with padding to maintain aspect ratio

                    Steps:
                    1. Resize: scale the longer edge to target size, keep aspect ratio
                    2. Pad: pad the shorter edge to target size
                    """
                    C, H, W = img.shape

                    # Calculate scale factor: scale longer edge to target size
                    scale = min(th / H, tw / W)
                    new_h = int(H * scale)
                    new_w = int(W * scale)

                    # Resize while maintaining aspect ratio
                    img_resized = T.Resize(size=(new_h, new_w), antialias=True)(img)

                    # Calculate padding to reach target size
                    pad_h = th - new_h
                    pad_w = tw - new_w
                    pad_top = pad_h // 2
                    pad_bottom = pad_h - pad_top
                    pad_left = pad_w // 2
                    pad_right = pad_w - pad_left

                    # Apply padding
                    img_padded = T.Pad(padding=[pad_left, pad_top, pad_right, pad_bottom], fill=0.0)(img_resized)

                    return img_padded
                return resize_with_pad

            transform_list.append(T.Lambda(create_resize_with_pad(target_h, target_w)))

            # 3. Augmentation (only apply during training)
            if phase == "train" and canonical_key in image_augmentation:
                aug_config = image_augmentation[canonical_key]

                # Random resized crop
                if "random_resized_crop" in aug_config:
                    crop_cfg = aug_config["random_resized_crop"]
                    transform_list.append(T.RandomResizedCrop(
                        size=(target_h, target_w),
                        scale=tuple(crop_cfg.get("scale", [0.95, 0.95])),
                        ratio=tuple(crop_cfg.get("ratio", [1.0, 1.0])),
                    ))

                # Rotation
                if "rotation" in aug_config:
                    rot_cfg = aug_config["rotation"]
                    transform_list.append(T.RandomRotation(
                        degrees=tuple(rot_cfg.get("degrees", [-5.0, 5.0])),
                        fill=rot_cfg.get("fill", 0.0),
                    ))

                # Color jitter
                if "color_jitter" in aug_config:
                    jitter_cfg = aug_config["color_jitter"]
                    transform_list.append(T.ColorJitter(
                        brightness=tuple(jitter_cfg.get("brightness", [0.7, 1.3])),
                        contrast=tuple(jitter_cfg.get("contrast", [0.6, 1.4])),
                        saturation=tuple(jitter_cfg.get("saturation", [0.5, 1.5])),
                        hue=jitter_cfg.get("hue", 0.0) if "hue" in jitter_cfg else 0.0,
                    ))

            # 4. Clamp values to [0, 1] range (augmentation can produce slight overflow)
            transform_list.append(T.Lambda(lambda x: torch.clamp(x, 0.0, 1.0)))

            # Compose all transforms
            transforms_dict[dataset_key] = T.Compose(transform_list)

        def wrapped_transform(item: dict) -> dict:
            """
            Apply corresponding transform to all images in item dict.
            Supports both single-frame and multi-frame inputs.

            Args:
                item: Dict returned by LeRobotDataset, containing images from various cameras
                      - Single frame: (C, H, W) numpy array or PIL Image or tensor
                      - Multi frame: (N, C, H, W) numpy array or tensor

            Returns:
                Modified item dict, images converted to:
                - Single frame: torch.Tensor (C, H, W) in [0, 1]
                - Multi frame: torch.Tensor (N, C, H, W) in [0, 1]
            """
            for dataset_key, transform in transforms_dict.items():
                if dataset_key in item:
                    img = item[dataset_key]

                    # Check if multi-frame: (N, C, H, W) or (N, H, W, C)
                    # LeRobot with delta_timestamps returns (N, C, H, W) tensors
                    if hasattr(img, 'ndim') and img.ndim == 4:
                        # Multi-frame: process each frame separately
                        transformed_frames = [transform(img[i]) for i in range(img.shape[0])]
                        item[dataset_key] = torch.stack(transformed_frames, dim=0)
                    else:
                        # Single-frame: let torchvision transforms handle it
                        item[dataset_key] = transform(img)

            return item

        return wrapped_transform

    def _load_normalization_stats(
        self,
        normalization_base_path: str,
        normalization_dataset_names: List[str],
        share_normalization_stats: bool = False,
    ) -> dict[str, NormStats]:
        base_path = pathlib.Path(normalization_base_path)

        normalization_stats: dict[str, Any] = {}

        # Always load all dataset-specific norms
        for name in normalization_dataset_names:
            norm_stats_path = base_path / name / "norm_stats.json"
            if not norm_stats_path.exists():
                raise FileNotFoundError(f"Normalization stats not found at: {norm_stats_path}, please run `tools/compute_norm_stats.py --config-path=<your-config-path>` to compute the normalization stats.")
            raw_stats = _normalize.deserialize_json(norm_stats_path.read_text())
            logging.info(f"Loaded normalization stats for dataset {name}:\n {_normalize.serialize_json(raw_stats)}")
            normalization_stats[name] = self._sanitize_norm_stats(raw_stats)

        # If share_normalization_stats is True, also load share_norm
        if share_normalization_stats:
            share_norm_path = base_path / "share_norm" / "norm_stats.json"
            if not share_norm_path.exists():
                raise FileNotFoundError(f"Shared normalization stats not found at: {share_norm_path}, please run `tools/compute_norm_stats.py --config-path=<your-config-path>` to compute the normalization stats.")
            raw_stats = _normalize.deserialize_json(share_norm_path.read_text())
            logging.info(f"Loaded shared normalization stats:\n {_normalize.serialize_json(raw_stats)}")
            normalization_stats["share_norm"] = self._sanitize_norm_stats(raw_stats)

        return normalization_stats

    def _sanitize_norm_stats(self, stats_map: Dict[str, NormStats]) -> Dict[str, NormStats]:
        sanitized: Dict[str, NormStats] = {}
        eps = 1e-6
        for key, stats in stats_map.items():
            std = stats.std.astype(np.float32)
            std = np.where(std == 0.0, eps, std)
            q01 = stats.q01.astype(np.float32) if stats.q01 is not None else None
            q99 = stats.q99.astype(np.float32) if stats.q99 is not None else None
            if q01 is not None and q99 is not None:
                scale = q99 - q01
                need_fix = scale == 0.0
                if np.any(need_fix):
                    q99 = np.where(need_fix, q01 + eps, q99)
            # Handle min/max if present
            min_val = stats.min.astype(np.float32) if stats.min is not None else None
            max_val = stats.max.astype(np.float32) if stats.max is not None else None
            sanitized[key] = NormStats(
                mean=stats.mean.astype(np.float32),
                std=std,
                min=min_val,
                max=max_val,
                q01=q01,
                q99=q99,
                count=stats.count
            )
        return sanitized

    def _normalize(self, x, stats: NormStats, mode: Literal["mean_std", "quantile"]):
        if mode == "mean_std":
            std = stats.std.astype(np.float32)
            std = np.where(std == 0.0, 1e-6, std)
            return ((x - stats.mean) / std).astype(np.float32)
        if mode == "quantile":
            assert stats.q01 is not None
            assert stats.q99 is not None
            scale = (stats.q99 - stats.q01).astype(np.float32)
            scale = np.where(scale == 0.0, 1e-6, scale)
            return (((x - stats.q01) / scale) * 2.0 - 1.0).astype(np.float32)
        raise ValueError(f"Unsupported normalization mode: {mode}")

    def _normalize_batch(self, x, stats: NormStats, mode: Literal["mean_std", "quantile"]):
        x = np.asarray(x, dtype=np.float32, copy=False)
        if mode == "mean_std":
            return ((x - stats.mean) / stats.std).astype(np.float32)
        if mode == "quantile":
            assert stats.q01 is not None
            assert stats.q99 is not None
            return (((x - stats.q01) / (stats.q99 - stats.q01)) * 2.0 - 1.0).astype(np.float32)
        raise ValueError(f"Unsupported normalization mode: {mode}")

    def _normalize_field_batch(
        self,
        batch: np.ndarray,
        field: str,
        instances: Sequence[Dict[str, Any]],
        *,
        stats_map: StatsMap | None,
        shared_stats: StatsBundle | None,
        mode: Literal["mean_std", "quantile", "none"],
    ) -> np.ndarray:
        batch = np.asarray(batch, dtype=np.float32, copy=False)

        if stats_map is None or mode == "none":
            return batch

        if shared_stats is not None:
            stats = shared_stats.get(field)
            if stats is None:
                raise KeyError(f"Shared normalization stats for field `{field}` not found.")
            return self._normalize_batch(batch, stats, mode)

        normalized = batch.copy()
        index_groups: Dict[str, List[int]] = {}

        for idx, instance in enumerate(instances):
            dataset_name = instance.get("dataset_name")
            if dataset_name is None:
                raise KeyError("Missing `dataset_name` in instance; unable to select normalization stats.")
            index_groups.setdefault(dataset_name, []).append(idx)

        for dataset_name, indices in index_groups.items():
            stats_bundle = stats_map.get(dataset_name)
            if stats_bundle is None:
                raise KeyError(f"Normalization stats for dataset `{dataset_name}` not found.")
            stats = stats_bundle.get(field)
            if stats is None:
                raise KeyError(f"Normalization stats for field `{field}` not found in dataset `{dataset_name}`.")
            normalized_subset = self._normalize_batch(normalized[indices], stats, mode)
            normalized[indices] = normalized_subset

        return normalized

    def _unnormalize_batch(self, x, stats: NormStats, mode: Literal["mean_std", "quantile"]):
        x = np.asarray(x, dtype=np.float32, copy=False)
        if mode == "mean_std":
            return x * stats.std + stats.mean
        elif mode == "quantile":
            assert stats.q01 is not None
            assert stats.q99 is not None
            return ((x + 1.0) / 2.0) * (stats.q99 - stats.q01) + stats.q01
        else:
            raise ValueError(f"Unsupported normalization mode: {mode}, expected one of {'mean_std', 'quantile'}")

    def _unnormalize_actions_batch(
        self,
        batch: np.ndarray,
        instances: Sequence[Dict[str, Any]] | None,
        *,
        stats_map: Dict[str, Dict[str, NormStats]] | None,
        shared_stats: Dict[str, NormStats] | None,
        mode: Literal["mean_std", "quantile", "none"],
    ) -> np.ndarray:
        batch = np.asarray(batch, dtype=np.float32, copy=False)

        if stats_map is None or mode == "none":
            return batch

        if shared_stats is not None:
            stats = shared_stats.get("actions")
            if stats is None:
                raise KeyError(f"Shared normalization stats for actions not found.")
            return self._unnormalize_batch(batch, stats, mode)

        unnormalized = batch.copy()
        groups = self._group_indices_by_dataset(instances or [])
        if not groups:
            groups = {"__all__": list(range(batch.shape[0]))}

        for dataset_name, indices in groups.items():
            stats_bundle = self._get_stats_bundle(stats_map, dataset_name)
            if stats_bundle is None:
                continue
            stats = stats_bundle.get("actions")
            if stats is None:
                continue
            unnormalized_subset = self._unnormalize_batch(unnormalized[indices], stats, mode)
            unnormalized[indices] = unnormalized_subset

        return unnormalized

    def _group_indices_by_dataset(
        self,
        instances: Sequence[Dict[str, Any]],
    ) -> Dict[str, List[int]]:
        groups: Dict[str, List[int]] = {}
        for idx, instance in enumerate(instances):
            dataset_name = instance.get("dataset_name", "__all__")
            groups.setdefault(dataset_name, []).append(idx)
        return groups

    @staticmethod
    def _get_stats_bundle(
        stats_map: Dict[str, Dict[str, NormStats]] | None,
        dataset_name: str,
    ) -> Dict[str, NormStats] | None:
        if stats_map is None:
            return None
        if dataset_name in stats_map:
            return stats_map[dataset_name]
        return stats_map.get("__all__")

    def _build_action_transform(
        self,
        action_mode: Literal["delta_so3", "delta_joints", "absolute"],
        delta_action_mask: tuple[int, ...] | None,
        *,
        state_axis: Literal["base", "torso"] = "base",
        action_axis: Literal["self", "state"] = "self",
    ) -> Optional[StateActionTransform]:
        if action_mode == "absolute":
            return None

        return StateActionTransform(
            action_mode,
            delta_action_mask,
            state_axis=state_axis,
            action_axis=action_axis,
        )

    def _apply_action_mode(
        self,
        state_batch: np.ndarray | None,
        actions_batch: np.ndarray | None,
        *,
        action_transform: Optional[StateActionTransform],
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        if actions_batch is None or action_transform is None:
            return state_batch, actions_batch

        return action_transform.apply(state_batch, actions_batch)

    @staticmethod
    def _select_and_pad_valid_dims(
        batch: np.ndarray | None,
        valid_ranges: dict[str, tuple[int, int]],
        *,
        max_dim: int,
    ) -> np.ndarray | None:
        if batch is None:
            return None

        batch = np.asarray(batch, dtype=np.float32, copy=False)
        segments: list[np.ndarray] = []

        for start, end in valid_ranges.values():
            if end > batch.shape[-1]:
                raise ValueError(f"valid_action range {(start, end)} exceeds batch dimension {batch.shape[-1]}.")
            segments.append(batch[..., start:end])

        if segments:
            selected = np.concatenate(segments, axis=-1)
        else:
            selected = np.empty((*batch.shape[:-1], 0), dtype=np.float32)

        current_dim = selected.shape[-1]
        if current_dim > max_dim:
            raise ValueError(f"Selected dimension {current_dim} exceeds max_action_dim={max_dim}.")

        if current_dim < max_dim:
            pad_width = [(0, 0)] * selected.ndim
            pad_width[-1] = (0, max_dim - current_dim)
            selected = np.pad(selected, pad_width, mode="constant", constant_values=0.0)

        return selected.astype(np.float32, copy=False)

    def compute_state_actions_normalization(self, instances: Sequence[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute the normalization statistics for the state and actions.

        This method is used as a collate_fn in DataLoader when computing normalization
        statistics. It applies the full data processing pipeline (selection, padding,
        delta transforms, and normalization) to state and action data.

        Args:
            instances: A sequence of dictionaries, each containing the state and actions.

        Returns:
            A tuple of numpy arrays: (normalized_state_batch, normalized_actions_batch)
        """
        state_key = self.key_mapping["state"]
        actions_key = self.key_mapping["actions"]
        state_batch = np.stack([instance[state_key] for instance in instances], axis=0).astype(np.float32, copy=False)
        actions_batch = np.stack([instance[actions_key] for instance in instances], axis=0).astype(np.float32, copy=False)
        episode_length_batch = np.stack([instance["episode_length"] for instance in instances], axis=0).astype(np.float32, copy=False)

        # Select and pad valid dimensions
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

        # Apply delta transformation (if configured)
        state_batch, actions_batch = self._apply_action_mode(
            state_batch,
            actions_batch,
            action_transform=self._action_transform,
        )
        return state_batch, actions_batch, episode_length_batch[..., None]