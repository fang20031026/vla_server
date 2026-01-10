import logging
import pathlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple, TypeAlias

import json
import torch
import numpy as np
from torchvision.transforms import v2 as T

from src.utils import normalize as _normalize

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
    """Helper that applies configurable action/state transforms in-place.

    This class handles:
    - Coordinate frame conversion (base, torso, abstorso)
    - Delta vs absolute action conversion
    - SO3 pose transformations

    Input shapes:
        state: (D,) where D is the state dimension
        actions: (T, D) where T is the action horizon
    """

    # Constants for pose dimensions
    TRANSLATION_DIM = 3  # Translation: x, y, z
    ROTATION_SO3_DIM = 6  # SO3 6D representation
    POSE_DIM = 9  # Full pose: translation (3) + rotation (6)
    ROTATION_MATRIX_DIM = 3  # 3x3 rotation matrix
    IDENTITY_INDICES = [3, 7]  # Indices for identity rotation in SO3 6D

    def __init__(
        self,
        mode: Literal["delta_joints", "delta_so3", "absolute"],
        mask: tuple[int, ...] | None,
        *,
        state_axis: Literal["base", "torso", "abstorso"] = "base",
        action_axis: Literal["self", "base", "torso"] = "self",
        action_valid_dim: dict[str, tuple[int, int]] | None = None,
    ) -> None:
        self.mode = mode
        self.state_axis = state_axis
        self.action_axis = action_axis
        self._action_valid_dim = action_valid_dim

        # Extract reference slices using map
        self._state_ref_slice, self._action_ref_slice = map(self._get_reference_slice, [state_axis, action_axis])

        # Pre-create identity pose template (1D vector)
        self._identity_pose_template = torch.zeros(self.POSE_DIM)
        self._identity_pose_template[self.IDENTITY_INDICES] = 1

        # Initialize mask for delta modes
        self._mask_info = self._prepare_mask_info(mask) if mode != "absolute" and mask is not None else None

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

    def _get_reference_slice(self, axis: str) -> slice | None:
        """Extract reference slice from action_valid_dim based on axis.

        Args:
            axis: Axis name (base, self, torso, abstorso, etc.)

        Returns:
            Slice for extracting reference pose from state, or None for identity transformation
        """
        # Identity axes that don't need reference from action_valid_dim
        if axis in ("base", "self"):
            return None

        # Map axis to the actual key in action_valid_dim (abstorso uses torso as reference)
        ref_key = "torso" if axis == "abstorso" else axis

        if self._action_valid_dim is None or ref_key not in self._action_valid_dim:
            raise ValueError(
                f"action_valid_dim with '{ref_key}' key is required for axis '{axis}'. "
                f"Please provide action_valid_dim dictionary with '{ref_key}' position."
            )
        return slice(*self._action_valid_dim[ref_key])

    def _create_reference_pose(self, state: torch.Tensor, ref_slice: slice | None) -> torch.Tensor:
        """Create reference pose from state or identity template."""
        if ref_slice is not None:
            return state[ref_slice].clone()
        # Return identity template
        return self._identity_pose_template.to(state.device, state.dtype).clone()

    # --- action transforms ---
    def apply_transforms(
        self,
        state: torch.Tensor,
        actions: torch.Tensor | None,
    ) -> None:
        """Apply coordinate frame conversion and optional delta conversion in-place.

        Args:
            state: State tensor, shape (D,) to transform in-place
            actions: Actions tensor, shape (T, D) to transform in-place (can be None)
        """
        # All modes need coordinate frame conversion if axis != base/self
        if self.mode in ["delta_so3", "absolute"]:
            state_ref_pose = self._create_reference_pose(state, self._state_ref_slice)
            action_ref_pose = self._create_reference_pose(state, self._action_ref_slice)
        else:
            state_ref_pose = action_ref_pose = None

        # For absolute mode, no processing needed if all axes are identity
        if self.mode == "absolute" and self._state_ref_slice is None and (actions is None or self._action_ref_slice is None):
            return

        # Process each segment
        for segment in self._mask_info.segments:
            if not segment.active:
                continue
            seg_slice = segment.slice

            # Handle SO3 pose segments
            if segment.length == self.POSE_DIM:
                state_segment = state[..., seg_slice]

                if self.mode == "delta_so3" and actions is not None:
                    # Compute delta in reference frame
                    actions_segment = actions[..., seg_slice]
                    delta_actions_segment = self._compute_delta_so3(
                        state_segment,
                        actions_segment,
                        ref_pose=action_ref_pose if self.action_axis != "self" else state_segment,
                    )
                    # Store delta in actions, transform state
                    actions[..., seg_slice] = delta_actions_segment
                    state[..., seg_slice] = self._transform_to_frame(state_segment, state_ref_pose)
                else:
                    # Apply coordinate frame conversion to state and actions
                    state[..., seg_slice] = self._transform_to_frame(state_segment, state_ref_pose)
                    if actions is not None and self.action_axis != "self":
                        actions[..., seg_slice] = self._transform_to_frame(actions[..., seg_slice], action_ref_pose)

            # Handle non-SO3 joint segments (only for delta_joints)
            elif self.mode == "delta_joints" and actions is not None:
                reference = state[..., seg_slice]
                target = actions[..., seg_slice]
                # Broadcast reference to match target shape
                while reference.ndim < target.ndim:
                    reference = reference.unsqueeze(-2)
                if reference.shape != target.shape:
                    reference = reference.expand_as(target)
                actions[..., seg_slice] = target - reference

        # Apply abstorso: replace state torso with identity
        if self.state_axis == "abstorso" and self._state_ref_slice is not None:
            state[..., self._state_ref_slice] = state_ref_pose

    def _compute_delta_so3(
        self,
        state_pose: torch.Tensor,
        action_poses: torch.Tensor,
        ref_pose: torch.Tensor,
    ) -> torch.Tensor:
        """Compute SO3 delta transformation from state to actions in reference frame.

        Args:
            state_pose: Current state pose, shape (POSE_DIM,)
            action_poses: Target action poses, shape (T, POSE_DIM)
            ref_pose: Reference coordinate frame pose, shape (POSE_DIM,)

        Returns:
            Delta poses in reference frame, shape (T, POSE_DIM)
        """
        # Extract translation and rotation from current state
        state_trans = state_pose[:self.TRANSLATION_DIM]
        state_rot = self._so3_to_matrix(state_pose[self.TRANSLATION_DIM:])

        # Extract translation and rotation from target actions (batch)
        action_trans = action_poses[:, :self.TRANSLATION_DIM]
        action_rot = self._so3_to_matrix(action_poses[:, self.TRANSLATION_DIM:])

        # Extract rotation from reference frame
        ref_rot = self._so3_to_matrix(ref_pose[self.TRANSLATION_DIM:])

        # Compute relative transformation in world frame
        delta_rot = action_rot @ state_rot.T
        delta_trans = action_trans - state_trans

        # Transform relative transformation to reference frame
        ref_rot_inv = ref_rot.T
        delta_rot = ref_rot_inv @ delta_rot @ ref_rot
        delta_trans = (ref_rot_inv @ delta_trans.T).T

        # Convert rotation matrix back to SO3 6D representation and concatenate
        delta_rot_so3 = self._matrix_to_so3(delta_rot)
        delta = torch.cat([delta_trans, delta_rot_so3], dim=1)

        return delta

    def _transform_to_frame(
        self,
        pose: torch.Tensor,
        frame_pose: torch.Tensor,
    ) -> torch.Tensor:
        """Transform pose to reference frame coordinate system.

        Args:
            pose: Pose to transform, shape (POSE_DIM,)
            frame_pose: Reference frame pose, shape (POSE_DIM,)

        Returns:
            Transformed pose, shape (POSE_DIM,)
        """
        # Extract translation and rotation
        pose_trans = pose[:self.TRANSLATION_DIM]
        pose_rot = self._so3_to_matrix(pose[self.TRANSLATION_DIM:])
        frame_trans = frame_pose[:self.TRANSLATION_DIM]
        frame_rot = self._so3_to_matrix(frame_pose[self.TRANSLATION_DIM:])

        # Transform to reference frame: R_frame.T @ (pose - frame)
        frame_rot_inv = frame_rot.T
        trans_rot = frame_rot_inv @ pose_rot
        trans_trans = frame_rot_inv @ (pose_trans - frame_trans)

        # Convert back to SO3 and concatenate
        trans_rot_so3 = self._matrix_to_so3(trans_rot)
        return torch.cat([trans_trans, trans_rot_so3])
        
    def restore_transforms(
        self,
        state: torch.Tensor,
        delta_actions: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Restore absolute actions from delta actions (inverse of apply_transforms).

        For delta_so3 mode:
        - delta_actions: converted from reference frame back to world frame
        - state: original world frame pose (not modified)

        For delta_joints mode:
        - delta_actions: add back to state (absolute restoration)

        Args:
            state: State tensor, shape (D,) containing pose information
            delta_actions: Delta actions tensor, shape (T, D) (can be None)

        Returns:
            Absolute actions tensor (restored from delta), shape (T, D)
        """
        # Early exit for absolute mode or no actions
        if self.mode == "absolute" or delta_actions is None or self._mask_info is None:
            return delta_actions
        # Ensure float32
        state, delta_actions = state.float(), delta_actions.float()

        # Clone to avoid modifying input
        absolute_actions = delta_actions.clone()

        # Pre-compute reference pose for delta_so3 mode
        action_ref_pose = self._create_reference_pose(state, self._action_ref_slice) if self.action_axis != "self" else None

        # Process each segment
        for segment in self._mask_info.segments:
            if not segment.active:
                continue
            seg_slice = segment.slice

            # Handle SO3 pose segments
            if self.mode == "delta_so3" and segment.length == self.POSE_DIM:
                state_segment = state[..., seg_slice]
                delta_segment = absolute_actions[..., seg_slice]

                # Restore delta in reference frame
                ref_pose = action_ref_pose if action_ref_pose is not None else state_segment
                absolute_actions[..., seg_slice] = self._restore_so3(
                    state_segment,
                    delta_segment,
                    ref_pose,
                )
            # Handle non-SO3 joint segments
            else:
                reference = state[..., seg_slice]
                target = absolute_actions[..., seg_slice]
                # Broadcast reference to match target shape
                while reference.ndim < target.ndim:
                    reference = reference.unsqueeze(-2)
                if reference.shape != target.shape:
                    reference = reference.expand_as(target)
                absolute_actions[..., seg_slice] = target + reference

        return absolute_actions
        
    def _restore_so3(
        self,
        state_pose: torch.Tensor,
        delta_poses: torch.Tensor,
        ref_pose: torch.Tensor,
    ) -> torch.Tensor:
        """Restore absolute SO3 poses from delta in reference frame.

        Args:
            state_pose: Current state pose, shape (POSE_DIM,)
            delta_poses: Delta poses, shape (T, POSE_DIM)
            ref_pose: Reference pose, shape (POSE_DIM,)

        Returns:
            Absolute poses, shape (T, POSE_DIM)
        """
        # Extract translation and rotation
        state_trans = state_pose[:self.TRANSLATION_DIM]
        delta_trans = delta_poses[:, :self.TRANSLATION_DIM]
        state_rot = self._so3_to_matrix(state_pose[self.TRANSLATION_DIM:])
        delta_rot = self._so3_to_matrix(delta_poses[:, self.TRANSLATION_DIM:])
        ref_rot = self._so3_to_matrix(ref_pose[self.TRANSLATION_DIM:])

        # Rd_world = R3 * Rd * R3^T
        delta_rot_world = torch.einsum(
            "ij,bjk,kl->bil",
            ref_rot,
            delta_rot,
            ref_rot.transpose(-2, -1),
        )  # (T, 3, 3)

        # R2 = Rd_world * R1
        restored_rot = delta_rot_world @ state_rot                           # (T, 3, 3)
        # T2 = R3 * Td + T1
        restored_trans = (ref_rot @ delta_trans.mT).mT + state_trans         # (T, 3)


        


        # Restore absolute rotation and translation
        # Use einsum for proper batch matrix multiplication
        # restored_rot = torch.einsum('ij,bjk,kl->bil', ref_rot, delta_rot, ref_rot.transpose(-2, -1))
        # restored_trans = (ref_rot @ delta_trans.mT).mT + state_trans

        # Convert back to SO3 and concatenate
        restored_rot_so3 = self._matrix_to_so3(restored_rot)
        return torch.cat([restored_trans, restored_rot_so3], dim=1)

    @staticmethod
    def _so3_to_matrix(so3: torch.Tensor) -> torch.Tensor:
        """Convert SO3 6D representation to 3x3 rotation matrix.

        Args:
            so3: SO3 6D representation tensor, shape (..., 6)

        Returns:
            3x3 rotation matrix tensor, shape (..., 3, 3)
        """
        # SO3 6D is stored as two 3D vectors (first two rows of rotation matrix)
        eps = 1e-8
        r1 = so3[..., :3]
        r2 = so3[..., 3:6]

        # Gram-Schmidt orthonormalization
        # Step 1: Normalize r1
        r1_norm = torch.linalg.norm(r1, dim=-1, keepdim=True)
        v1 = r1 / torch.clamp(r1_norm, min=eps)

        # Step 2: Make r2 orthogonal to v1, then normalize
        v2 = r2 - torch.sum(r2 * v1, dim=-1, keepdim=True) * v1
        v2_norm = torch.linalg.norm(v2, dim=-1, keepdim=True)
        v2 = v2 / torch.clamp(v2_norm, min=eps)

        # Step 3: Compute v3 as cross product to ensure right-handed system
        v3 = torch.cross(v1, v2, dim=-1)
        v3_norm = torch.linalg.norm(v3, dim=-1, keepdim=True)
        v3 = v3 / torch.clamp(v3_norm, min=eps)

        # Stack to form rotation matrix: (..., 3, 3)
        return torch.stack([v1, v2, v3], dim=-2)

    @staticmethod
    def _matrix_to_so3(matrix: torch.Tensor) -> torch.Tensor:
        """Convert 3x3 rotation matrix to SO3 6D representation.

        Args:
            matrix: 3x3 rotation matrix tensor, shape (..., 3, 3)

        Returns:
            SO3 6D representation tensor, shape (..., 6)
        """
        # Take first two rows and flatten: (..., 6)
        return matrix[..., :2, :].reshape(*matrix.shape[:-2], StateActionTransform.ROTATION_SO3_DIM)


class BaseProcessor:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def generate_mock_observation(self) -> Dict[str, Any]:
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement generate_mock_observation()"
        )

    def _load_advantage_threshold(
        self,
        advantage_use: bool,
        normalization_base_path: str,
        advantage_threshold_ratio: Dict[str, int]
    ) -> Dict[str, float]:
        """Load advantage threshold from advantage_statistics.json based on threshold ratio.
        Args:
            normalization_base_path: Base path where advantage_statistics.json is located
            advantage_threshold_ratio: Dict mapping dataset_name to percentile (0-100)
                Example: {"play_block": 50, "popcorn": 60}
        Returns:
            Dict mapping dataset_name to advantage threshold value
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

        # Load advantage statistics
        with open(advantage_stats_path, 'r') as f:
            advantage_stats = json.load(f)

        # Extract thresholds based on ratios
        advantage_thresholds = {}
        for dataset_name, percentile in advantage_threshold_ratio.items():
            if dataset_name not in advantage_stats:
                raise KeyError(
                    f"Dataset '{dataset_name}' not found in advantage statistics. "
                    f"Available datasets: {list(advantage_stats.keys())}"
                )

            dataset_stats = advantage_stats[dataset_name]
            percentiles = dataset_stats.get("percentiles", {})

            # Convert percentile to string key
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
            # logging.info(f"Loaded normalization stats for dataset {key}:\n {_normalize.serialize_json(normalization_stats[key])}")

        return normalization_stats

    def _sanitize_norm_stats(self, stats_map: Dict[str, NormStats]) -> Dict[str, NormStats]:
        sanitized: Dict[str, NormStats] = {}
        eps = 1e-4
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
    
    def _normalize(self, x: torch.Tensor, stats: NormStats, mode: Literal["mean_std", "quantile"]) -> torch.Tensor:
        """Normalize a single sample tensor.

        Args:
            x: Tensor to normalize, shape (...)
            stats: Normalization statistics
            mode: Normalization mode

        Returns:
            Normalized tensor, same shape as input
        """
        x = x.float()  # Ensure float32
        if mode == "mean_std":
            return (x - torch.from_numpy(stats.mean).float()) / torch.from_numpy(stats.std).float()
        # mode == "quantile"
        assert stats.q01 is not None
        assert stats.q99 is not None
        q01 = torch.from_numpy(stats.q01).float()
        q99 = torch.from_numpy(stats.q99).float()
        scale = q99 - q01
        scale = torch.where(scale == 0.0, 1e-6, scale)
        x_norm = ((x - q01) / scale) * 2.0 - 1.0
        x_norm = torch.clamp(x_norm, -1.1, 1.1)
        return x_norm

    def _unnormalize(self, x: torch.Tensor, stats: NormStats, mode: Literal["mean_std", "quantile"]) -> torch.Tensor:
        """Unnormalize a single sample tensor.

        Args:
            x: Tensor to unnormalize, shape (...)
            stats: Normalization statistics
            mode: Normalization mode

        Returns:
            Unnormalized tensor, same shape as input
        """
        x = x.float()  # Ensure float32
        if mode == "mean_std":
            return x * torch.from_numpy(stats.std).float() + torch.from_numpy(stats.mean).float()
        # mode == "quantile"
        assert stats.q01 is not None
        assert stats.q99 is not None
        q01 = torch.from_numpy(stats.q01).float()
        q99 = torch.from_numpy(stats.q99).float()
        return ((x + 1.0) / 2.0) * (q99 - q01) + q01

    def compute_state_actions_normalization(self, instances: Sequence[Dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        state_key = self.key_mapping["state"]
        actions_key = self.key_mapping["actions"]
        state_batch = np.stack([instance[state_key] for instance in instances], axis=0).astype(np.float32, copy=False)
        actions_batch = np.stack([instance[actions_key] for instance in instances], axis=0).astype(np.float32, copy=False)
        episode_length_batch = np.stack([instance["episode_length"] for instance in instances], axis=0).astype(np.float32, copy=False)
        return state_batch, actions_batch, episode_length_batch[..., None]


    # ========== Per-Sample Transform Composition Framework ==========
    def build_input_transforms(self) -> Optional[Callable]:
        """
        Build the per-sample transform pipeline.

        This method should be overridden by subclasses to provide custom transform logic.

        Returns:
            A callable that transforms a single sample dict, or None if no transforms are needed.
        """
        return None

    def build_output_transforms(self) -> Optional[Callable]:
        """
        Build the per-sample transform pipeline.

        This method should be overridden by subclasses to provide custom transform logic.

        Returns:
            A callable that transforms a single sample dict, or None if no transforms are needed.
        """
        return None

    def build_eval_transforms(self) -> Optional[Callable]:
        """
        Build the per-sample transform pipeline.

        This method should be overridden by subclasses to provide custom transform logic.

        Returns:
            A callable that transforms a single sample dict, or None if no transforms are needed.
        """
        return None
        
    @staticmethod
    def compose_transforms(transforms: List[Callable]) -> Callable:
        """
        Compose multiple transforms into a single transform function.

        Args:
            transforms: List of transform functions, each taking and returning a sample dict

        Returns:
            A composed transform that applies all transforms sequentially
        """
        def composed_transform(sample: Dict[str, Any]) -> Dict[str, Any]:
            for transform in transforms:
                sample = transform(sample)
            return sample
        return composed_transform

    @staticmethod
    def create_default_prompt_transform(
        default_prompts: Dict[str, str],
        prompt_key: str = "prompt",
    ) -> Callable:
        """
        Create a transform that replaces sample prompts with default prompts based on dataset_name.

        Args:
            default_prompts: Dict mapping dataset_name to default prompt string
                             e.g., {"dataset_a": "pick up the object", "dataset_b": "move to target"}
            prompt_key: Key name for prompt in the sample dict (default: "prompt")

        Returns:
            A transform function that replaces prompts with defaults based on dataset_name.
            If dataset_name is not found in default_prompts, the original prompt is preserved.
        """
        def default_prompt_transform(sample: Dict[str, Any]) -> Dict[str, Any]:
            dataset_name = sample.get("dataset_name")
            if dataset_name is not None and dataset_name in default_prompts:
                sample[prompt_key] = default_prompts[dataset_name]
            return sample

        return default_prompt_transform

    @staticmethod
    def create_image_transform(
        images_mapping: Dict[str, str],
        image_resolution: Dict[str, Tuple[int, int]],
        image_augmentation: Dict[str, Dict[str, Any]],
        phase: Literal["train", "eval"],
        rescale_to_minus_one_one: bool = False,
    ) -> Callable:
        """
        Create image transform function for per-sample processing.

        Args:
            images_mapping: Mapping from canonical camera names to dataset keys,
                          e.g., {"head": "cam_high", "left_wrist": "cam_left_wrist"}
            image_resolution: Target resolution for each camera
            image_augmentation: Augmentation config for each camera
            phase: "train" or "eval"
            rescale_to_minus_one_one: If True, rescale from [0, 1] to [-1, 1]

        Returns:
            A function that takes a sample dict and returns modified sample with transformed images
        """
        is_train = phase == "train"

        # Create transform pipeline for each camera
        transforms_dict = {}

        for canonical_key, dataset_key in images_mapping.items():
            target_h, target_w = image_resolution.get(canonical_key, (224, 224))

            transform_list = [
                T.ToImage(),
                T.ToDtype(torch.float32, scale=True),
            ]

            # 2. Resize with padding (maintain aspect ratio)
            # Use default arguments to capture loop variables
            def make_resize_with_pad(th, tw):
                def resize_with_pad(img):
                    _, H, W = img.shape
                    scale = min(th / H, tw / W)
                    new_h, new_w = int(H * scale), int(W * scale)
                    img_resized = T.Resize(size=(new_h, new_w), antialias=True)(img)
                    pad_h, pad_w = th - new_h, tw - new_w
                    padding = [pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2]
                    return T.Pad(padding=padding, fill=0.0)(img_resized)
                return resize_with_pad

            transform_list.append(T.Lambda(make_resize_with_pad(target_h, target_w)))

            # 3. Augmentation (only apply during training)
            if is_train and canonical_key in image_augmentation:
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

            # 4. Clamp and optional rescale
            if rescale_to_minus_one_one:
                transform_list.append(T.Lambda(lambda x: torch.clamp(x, 0.0, 1.0) * 2.0 - 1.0))
            else:
                transform_list.append(T.Lambda(lambda x: torch.clamp(x, 0.0, 1.0)))

            # Compose all transforms
            transforms_dict[dataset_key] = T.Compose(transform_list)

        # Pre-compute keys for faster iteration and build resolution lookup
        dataset_keys = list(transforms_dict.keys())
        # Create reverse mapping from dataset_key to canonical_key for resolution lookup
        reverse_mapping = {v: k for k, v in images_mapping.items()}

        def image_transform(sample: Dict[str, Any]) -> Dict[str, Any]:
            """Apply image transforms to all images in sample dict."""
            for dataset_key in dataset_keys:
                mask_key = f"{dataset_key}_mask"

                if dataset_key not in sample:
                    # Create a masked (zero) placeholder image with correct resolution
                    canonical_key = reverse_mapping.get(dataset_key, "default")
                    target_h, target_w = image_resolution.get(canonical_key, (224, 224))
                    placeholder = torch.zeros((3, target_h, target_w), dtype=torch.float32)
                    if rescale_to_minus_one_one:
                        placeholder = placeholder * 2.0 - 1.0  # Range: [-1, 1]
                    sample[dataset_key] = placeholder
                    sample[mask_key] = torch.tensor(False, dtype=torch.bool)  # Mark as masked (invalid)
                    continue

                img = sample[dataset_key]
                transform = transforms_dict[dataset_key]

                if isinstance(img, np.ndarray):
                    img = torch.from_numpy(img.copy())

                # Check if multi-frame: (N, C, H, W)
                if img.ndim == 4:
                    # Multi-frame: process each frame separately
                    num_frames = img.shape[0]
                    sample[dataset_key] = torch.stack([transform(img[i]) for i in range(num_frames)], dim=0)
                else:
                    # Single-frame
                    sample[dataset_key] = transform(img)

                sample[mask_key] = torch.tensor(True, dtype=torch.bool)  # Mark as valid (not masked)

            return sample

        return image_transform

    @staticmethod
    def create_select_pad_transform(
        field_keys: List[str],
        action_valid_dim: Dict[str, tuple[int, int]],
        action_max_dim: int,
    ) -> Callable:
        """
        Create field selection and padding transform for per-sample processing.

        Args:
            field_keys: List of field keys to apply selection and padding (e.g., ["state", "actions"])
            action_valid_dim: Valid action dimension ranges per body part
            action_max_dim: Maximum action dimension after padding

        Returns:
            A function that takes a sample dict and returns modified sample with selected/padded fields
        """

        # Pre-compute valid ranges and selected dimension
        valid_ranges = list(action_valid_dim.values())
        selected_dim = sum(end - start for start, end in valid_ranges)

        # Validate selected_dim against action_max_dim
        if selected_dim > action_max_dim:
            raise ValueError(f"Selected dimension {selected_dim} exceeds action_max_dim={action_max_dim}.")

        def select_and_pad_transform(sample: Dict[str, Any]) -> Dict[str, Any]:
            """Select and pad valid dimensions for specified fields in a single sample."""

            for key in field_keys:
                if key not in sample or sample[key] is None:
                    continue
                data = sample[key]

                # Convert to tensor if needed
                if isinstance(data, np.ndarray):
                    data = torch.from_numpy(data.copy()).float()

                # Validate data dimension
                data_dim = data.shape[-1]
                for start, end in valid_ranges:
                    if end > data_dim:
                        raise ValueError(f"action_valid_dim range ({start}, {end}) exceeds data dimension {data_dim}.")

                # Create output tensor with target dimension (avoid cat + pad)
                output_shape = (*data.shape[:-1], action_max_dim)
                output = torch.zeros(output_shape, dtype=torch.float32)

                # Copy selected segments to output
                offset = 0
                for start, end in valid_ranges:
                    segment_len = end - start
                    output[..., offset:offset + segment_len] = data[..., start:end]
                    offset += segment_len

                sample[key] = output

            return sample

        return select_and_pad_transform

    @staticmethod
    def create_action_transform(
        mode: Literal["apply", "restore"],
        state_key: str,
        actions_key: str | None,
        action_mode: Literal["delta_so3", "delta_joints", "absolute"],
        action_delta_mask: Optional[Tuple[int, ...]],
        state_axis: Literal["base", "torso", "abstorso"],
        action_axis: Literal["self", "base", "torso"],
        action_valid_dim: Optional[dict[str, tuple[int, int]]] = None,
    ) -> Callable:
        """
        Create a transform that applies action mode transformation or restores actions.

        Args:
            mode: "apply" for forward transform, "restore" for inverse transform
            state_key: Key name for state in the sample dict
            actions_key: Key name for actions in the sample dict
            action_mode: Action mode (delta_so3, delta_joints, or absolute)
            action_delta_mask: Mask for delta actions
            state_axis: State axis reference frame (base, torso, or abstorso)
            action_axis: Action axis reference frame (self, base, or torso)
            action_valid_dim: Dictionary mapping body part names to (start, end) indices

        Returns:
            A transform function that applies action mode transformation or restoration
        """
        # Create action transform instance
        action_transform = StateActionTransform(
            action_mode,
            action_delta_mask,
            state_axis=state_axis,
            action_axis=action_axis,
            action_valid_dim=action_valid_dim,
        )

        def action_transform_fn(sample: Dict[str, Any]) -> Dict[str, Any]:
            # Get state and actions from sample
            state = sample.get(state_key)
            actions = sample.get(actions_key) if actions_key else None
            if state is None and actions is None:
                return sample

            # Convert to tensor if numpy
            if state is not None and isinstance(state, np.ndarray):
                state = torch.from_numpy(state).float()
            if actions is not None and isinstance(actions, np.ndarray):
                actions = torch.from_numpy(actions).float()

            # Apply transformation based on mode
            if mode == "apply":
                # Forward transform
                action_transform.apply_transforms(state, actions)
                # Store back to sample
                if state is not None:
                    sample[state_key] = state
                if actions is not None:
                    sample[actions_key] = actions
            else:  # mode == "restore"
                # Inverse transform (restore)
                restored_actions = action_transform.restore_transforms(state, actions)
                if restored_actions is not None:
                    sample[actions_key] = restored_actions

            return sample

        return action_transform_fn


    def create_normalize_transform(
        self,
        field_mapping: Dict[str, str],
        normalization_stats: StatsMap | None = None,
        normalization_stats_share: bool = True,
        mode: Literal["mean_std", "quantile", "none"] = "quantile",
    ) -> Callable:
        """
        Create a normalization transform for single samples.

        Args:
            field_mapping: Dict mapping norm_stats_key -> dataset_key
                           e.g., {"state": "state", "actions": "actions"}
            normalization_stats: StatsMap from load_normalization_stats
            shared_stats: Shared stats dictionary
            mode: Normalization mode

        Returns:
            A transform function that normalizes single samples
        """
        def normalize_transform(sample: Dict[str, Any]) -> Dict[str, Any]:
            """Apply normalization to a single sample."""
            if mode == "none" or normalization_stats is None:
                return sample

            # Get stats for this dataset
            if normalization_stats_share:
                stats_bundle = normalization_stats.get("share_norm")
            else:
                # Need dataset_name to get stats from normalization_stats
                sample_dataset = sample.get("dataset_name")
                if sample_dataset is None:
                    raise KeyError("Missing `dataset_name` in sample; unable to select normalization stats.")
                stats_bundle = normalization_stats.get(sample_dataset)
                if stats_bundle is None:
                    raise KeyError(f"Normalization stats for dataset `{sample_dataset}` not found.")

            # Normalize each field
            for stats_key, dataset_key in field_mapping.items():
                if dataset_key not in sample or sample[dataset_key] is None:
                    continue

                data = sample[dataset_key]
                # Convert to tensor if numpy
                if isinstance(data, np.ndarray):
                    data = torch.from_numpy(data).float()

                # Get stats for this field
                stats = stats_bundle.get(stats_key)
                if stats is None:
                    raise KeyError(f"Normalization stats for field `{stats_key}` not found.")

                # Apply normalization and store back to dataset key
                sample[dataset_key] = self._normalize(data, stats, mode)

            return sample

        return normalize_transform

    def create_unnormalize_transform(
        self,
        field_mapping: Dict[str, str],
        normalization_stats: StatsMap | None = None,
        normalization_stats_share: bool = True,
        mode: Literal["mean_std", "quantile", "none"] = "quantile",
    ) -> Callable:
        """
        Create an unnormalization transform for single samples.

        Args:
            field_mapping: Dict mapping norm_stats_key -> dataset_key
                           e.g., {"state": "state", "actions": "actions"}
            normalization_stats: StatsMap from load_normalization_stats
            shared_stats: Shared stats dictionary
            mode: Normalization mode

        Returns:
            A transform function that unnormalizes single samples
        """
        def unnormalize_transform(sample: Dict[str, Any]) -> Dict[str, Any]:
            """Apply unnormalization to a single sample."""
            if mode == "none" or normalization_stats is None:
                return sample

            # Get stats for this dataset
            if normalization_stats_share:
                stats_bundle = normalization_stats.get("share_norm")
            else:
                # Need dataset_name to get stats from normalization_stats
                sample_dataset = sample.get("dataset_name")
                if sample_dataset is None:
                    raise KeyError("Missing `dataset_name` in sample; unable to select normalization stats.")
                stats_bundle = normalization_stats.get(sample_dataset)
                if stats_bundle is None:
                    raise KeyError(f"Normalization stats for dataset `{sample_dataset}` not found.")

            # Unnormalize each field
            for stats_key, dataset_key in field_mapping.items():
                if dataset_key not in sample or sample[dataset_key] is None:
                    continue

                data = sample[dataset_key]
                # Convert to tensor if numpy
                if isinstance(data, np.ndarray):
                    data = torch.from_numpy(data).float()

                # Get stats for this field
                stats = stats_bundle.get(stats_key)
                if stats is None:
                    raise KeyError(f"Normalization stats for field `{stats_key}` not found.")

                # Apply unnormalization and store back to dataset key
                sample[dataset_key] = self._unnormalize(data, stats, mode)

            return sample

        return unnormalize_transform

    def create_advantage_prefix_transform(
        self,
        advantage_use: bool,
        advantage_threshold: Dict[str, float],
        advantage_dropout: float,
        phase: Literal["train", "eval"],
    ) -> Callable:
        """Create transform to add advantage-based prefix ("positive "/"negative ") to prompt.

        Args:
            advantage_use: Whether to use advantage-based filtering
            advantage_threshold: Dict mapping dataset_name to threshold value
            advantage_dropout: Probability of dropping advantage prefix during training
            phase: Training or evaluation phase
        """

        def get_advantage_prefix(sample: Dict[str, Any]) -> str:
            if phase == "eval":
                return "positive"
            if "advantage" not in sample or torch.rand(1).item() <= advantage_dropout:
                return ""

            # Get dataset-specific threshold
            dataset_name = sample.get("dataset_name", None)
            threshold = advantage_threshold[dataset_name]
            advantage_value = sample["advantage"]
            advantage_value = float(advantage_value.item() if torch.is_tensor(advantage_value) else advantage_value)
            return "positive" if advantage_value >= threshold else "negative"


        def advantage_prefix_transform(sample: Dict[str, Any]) -> Dict[str, Any]:
            if not advantage_use:
                return sample

            prefix = get_advantage_prefix(sample)
            sample["advantage_prefix"] = prefix

            return sample

        return advantage_prefix_transform

    def create_remove_padding_transform(
        self,
        field_keys: List[str],
        action_valid_dim: dict[str, tuple[int, int]],
    ) -> Callable:
        """
        Create a transform to remove padding dimensions from tensor fields.

        Args:
            field_keys: List of field keys to remove padding from (e.g., ["actions"])
            action_valid_dim: Dictionary mapping body part names to (start, end) indices

        Returns:
            A transform function that removes padding dimensions
        """
        valid_dim = sum(max(0, end - start) for start, end in action_valid_dim.values())

        def remove_padding_transform(sample: Dict[str, Any]) -> Dict[str, Any]:
            for field_key in field_keys:
                if field_key in sample and sample[field_key] is not None:
                    field = sample[field_key]
                    if valid_dim < field.shape[-1]:
                        sample[field_key] = field[..., : valid_dim]
            return sample

        return remove_padding_transform