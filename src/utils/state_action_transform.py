"""State and action transformation utilities for coordinate frame conversion and delta actions."""

from dataclasses import dataclass
from typing import Any, Literal

import torch

# from src.utils import geometry as _geometry
from src.utils.constant import IDENTITY_INDICES, POSE_DIM, TRANSLATION_DIM

@dataclass(frozen=True)
class ParsedSegment:
    """Parsed segment configuration for action space."""
    key: str                          # segment name (e.g., "left_arm")
    dim: tuple[int, int]              # dimension range in original data
    type: Literal["so3", "joint"]     # representation type
    delta: bool                       # True for delta mode, False for absolute
    transformed_slice: slice          # position after select_pad (computed at runtime)
    frame_ref: str | None = None      # reference frame for coordinate transformation (only for type="so3")

    @property
    def length(self) -> int:
        return self.dim[1] - self.dim[0]
    
##############################################################################
def so3_to_matrix(so3: torch.Tensor) -> torch.Tensor:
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

def matrix_to_so3(matrix: torch.Tensor) -> torch.Tensor:
    return matrix[..., :2, :].reshape(*matrix.shape[:-2], 6)
##############################################################################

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

    def __init__(
        self,
        state_space: dict[str, Any],
        action_space: dict[str, Any],
    ) -> None:
        """Initialize StateActionTransform with separate state and action configurations.

        Args:
            state_space: Per-segment configuration dict for state.
            action_space: Per-segment configuration dict for action.
        """
        self._state_config = state_space.copy()
        self._action_config = action_space.copy()
        self._state_segments = self._parse_segments(state_space)
        self._action_segments = self._parse_segments(action_space)

        # Pre-create identity pose template
        self._identity_pose = torch.zeros(POSE_DIM)
        self._identity_pose[list(IDENTITY_INDICES)] = 1.0

    def _parse_segments(
        self,
        config: dict[str, dict],
    ) -> dict[str, ParsedSegment]:
        """Parse and validate segment config, compute transformed positions."""
        segments: dict[str, ParsedSegment] = {}
        offset = 0

        for key, seg_config in config.items():
            if "dim" not in seg_config:
                raise ValueError(f"Segment '{key}' missing required 'dim' field")
            if "type" not in seg_config:
                raise ValueError(f"Segment '{key}' missing required 'type' field")

            start, end = seg_config["dim"]
            length = end - start
            seg_type = seg_config["type"]

            if seg_type == "so3" and length != POSE_DIM:
                raise ValueError(
                    f"Segment '{key}' has type='so3' but dim length {length} != {POSE_DIM}"
                )

            segments[key] = ParsedSegment(
                key=key,
                dim=(start, end),
                type=seg_type,
                delta=seg_config.get("delta", False),
                transformed_slice=slice(offset, offset + length),
                frame_ref=seg_config.get("frame_ref"),
            )
            offset += length

        self._validate_refs(segments)
        return segments

    # def _validate_refs(self, segments: dict[str, ParsedSegment]) -> None:
    def _validate_refs(self, segments: dict[str, ParsedSegment]) -> None:
        """Validate that all reference keys point to valid segments or special values."""
        valid_refs = {"base", "self", "self_rot"} | set(segments.keys())

        for key, seg in segments.items():
            if seg.type != "so3":
                continue
            if seg.frame_ref not in valid_refs:
                raise ValueError(
                    f"Segment '{key}' has invalid frame_ref '{seg.frame_ref}'. "
                    f"Valid values: {valid_refs}"
                )

    def _get_ref_pose(
        self,
        ref_key: str,
        segment_key: str,
        original_poses: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Get reference pose by key.

        Args:
            ref_key: Reference key ("base", "self", or segment name)
            segment_key: Current segment's key (used when ref_key is "self")
            original_poses: Dict of original poses before transformation
        """
        if ref_key == "base":
            return self._identity_pose.to(
                original_poses[segment_key].device,
                original_poses[segment_key].dtype
            ).clone()
        if ref_key == "self":
            return original_poses[segment_key].clone()
        ##############################################################################
        if ref_key == "self_rot":
            # Local-frame clockwise 90° around z-axis: Rz(-90)
            self_pose = original_poses[segment_key].clone()
            self_rot = so3_to_matrix(self_pose[TRANSLATION_DIM:])
            rot_z_cw_90 = torch.tensor(
                [[0.0, 1.0, 0.0],
                 [-1.0, 0.0, 0.0],
                 [0.0, 0.0, 1.0]],
                dtype=self_rot.dtype,
                device=self_rot.device,
            )
            rotated_ref = self_pose.clone()
            rotated_ref[TRANSLATION_DIM:] = matrix_to_so3(self_rot @ rot_z_cw_90)
            return  rotated_ref
        ##############################################################################
        if ref_key in original_poses:
            return original_poses[ref_key].clone()
        raise ValueError(f"Unknown reference key: '{ref_key}'")

    @staticmethod
    def _broadcast_to_target(reference: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Broadcast reference tensor to match target tensor shape."""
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
        """Apply per-segment reference frame conversion and delta conversion in-place.

        Args:
            state: State tensor of shape (D,) where D is state dimension
            actions: Actions tensor of shape (T, D) where T is action horizon, or None
        """
        # Step 1: Snapshot all segment poses before transformation (prevent cross-reference pollution)
        # Use state_segments for state pose extraction
        original_poses: dict[str, torch.Tensor] = {}
        for key, seg in self._state_segments.items():
            original_poses[key] = state[..., seg.transformed_slice].clone()

        # Step 2: Process state using state_segments
        for key, seg in self._state_segments.items():
            s = seg.transformed_slice
            state_segment = state[..., s]

            if not seg.delta:
                continue

            frame_ref_pose = self._get_ref_pose(seg.frame_ref, key, original_poses)

            if seg.type == "so3":
                state[..., s] = self._transform_to_frame(state_segment, frame_ref_pose)

        # Step 3: Process actions using action_segments (if actions provided)
        if actions is not None:
            # Re-snapshot poses for action processing (use original untransformed state poses)
            for key, seg in self._action_segments.items():
                s = seg.transformed_slice
                action_segment = actions[..., s]

                if not seg.delta:
                    continue

                # Get the original state pose for this segment
                state_pose = original_poses.get(key)
                if state_pose is None:
                    continue

                frame_ref_pose = self._get_ref_pose(seg.frame_ref, key, original_poses)

                if seg.type == "so3":
                    actions[..., s] = self._compute_delta_so3(
                        state_pose, action_segment, frame_ref_pose
                    )
                elif seg.type == "joint":
                    reference = self._broadcast_to_target(state_pose, action_segment)
                    actions[..., s] = action_segment - reference

    def _compute_delta_so3(
        self,
        state_pose: torch.Tensor,
        action_poses: torch.Tensor,
        ref_pose: torch.Tensor,
    ) -> torch.Tensor:
        """Compute SO3 delta transformation from state to actions in reference frame."""
        state_trans = state_pose[:TRANSLATION_DIM]
        state_rot = so3_to_matrix(state_pose[TRANSLATION_DIM:])
        action_trans = action_poses[:, :TRANSLATION_DIM]
        action_rot = so3_to_matrix(action_poses[:, TRANSLATION_DIM:])
        ref_rot = so3_to_matrix(ref_pose[TRANSLATION_DIM:])

        # Compute relative transformation in world frame
        delta_rot = action_rot @ state_rot.T
        delta_trans = action_trans - state_trans

        # Transform to reference frame
        ref_rot_inv = ref_rot.T
        delta_rot = ref_rot_inv @ delta_rot @ ref_rot
        delta_trans = (ref_rot_inv @ delta_trans.T).T

        return torch.cat([delta_trans, matrix_to_so3(delta_rot)], dim=1)

    def _transform_to_frame(
        self,
        pose: torch.Tensor,
        frame_pose: torch.Tensor,
    ) -> torch.Tensor:
        """Transform pose to reference frame coordinate system."""
        pose_trans = pose[:TRANSLATION_DIM]
        pose_rot = so3_to_matrix(pose[TRANSLATION_DIM:])
        frame_trans = frame_pose[:TRANSLATION_DIM]
        frame_rot = so3_to_matrix(frame_pose[TRANSLATION_DIM:])

        frame_rot_inv = frame_rot.T
        trans_rot = frame_rot_inv @ pose_rot
        trans_trans = frame_rot_inv @ (pose_trans - frame_trans)

        return torch.cat([trans_trans, matrix_to_so3(trans_rot)])

    def restore_transforms(
        self,
        state: torch.Tensor,
        delta_actions: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Restore absolute actions from delta actions (inverse of apply_transforms).

        Args:
            state: State tensor (after apply_transforms, used as reference)
            delta_actions: Delta actions tensor, or None
        """
        if delta_actions is None:
            return None

        state = state.float()
        absolute_actions = delta_actions.float().clone()

        # Snapshot state poses using state_segments
        original_poses: dict[str, torch.Tensor] = {}
        for key, seg in self._state_segments.items():
            original_poses[key] = state[..., seg.transformed_slice].clone()

        # Restore actions using action_segments
        for key, seg in self._action_segments.items():
            s = seg.transformed_slice

            if not seg.delta:
                continue

            state_segment = original_poses.get(key)
            if state_segment is None:
                continue

            frame_ref_pose = self._get_ref_pose(seg.frame_ref, key, original_poses)

            if seg.type == "so3":
                absolute_actions[..., s] = self._restore_so3(
                    state_segment, absolute_actions[..., s], frame_ref_pose
                )

            elif seg.type == "joint":
                reference = self._broadcast_to_target(state_segment, absolute_actions[..., s])
                absolute_actions[..., s] = absolute_actions[..., s] + reference

        return absolute_actions

    def _restore_so3(
        self,
        state_pose: torch.Tensor,
        delta_poses: torch.Tensor,
        ref_pose: torch.Tensor,
    ) -> torch.Tensor:
        """Restore absolute SO3 poses from delta in reference frame."""
        state_trans = state_pose[:TRANSLATION_DIM]
        delta_trans = delta_poses[:, :TRANSLATION_DIM]
        state_rot = so3_to_matrix(state_pose[TRANSLATION_DIM:])
        delta_rot = so3_to_matrix(delta_poses[:, TRANSLATION_DIM:])
        ref_rot = so3_to_matrix(ref_pose[TRANSLATION_DIM:])

        # Transform delta rotation from reference frame to world frame
        delta_rot_world = torch.einsum(
            "ij,bjk,kl->bil", ref_rot, delta_rot, ref_rot.T
        )
        restored_rot = delta_rot_world @ state_rot
        restored_trans = (ref_rot @ delta_trans.mT).mT + state_trans

        return torch.cat([restored_trans, matrix_to_so3(restored_rot)], dim=1)
