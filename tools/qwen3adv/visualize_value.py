"""
Visualize per-frame advantage values on trajectories.

For each frame in an episode, computes the advantage by comparing:
- state1: the first frame of the episode
- state2: the current frame

The advantage (state2 - state1) represents the progress/value of the current frame.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import tyro
import yaml
from tqdm import tqdm
from transformers import HfArgumentParser

from src.datasets.dataset import _resolve_lerobot_dataset
from src.trainer import CustomTrainingArguments, DataArguments, ModelArguments
from src.utils.logging import setup_logging


@dataclasses.dataclass
class Args:
    """Advantage visualization arguments."""

    config_path: str
    output_dir: str = "./advantage_visualizations"
    num_trajectories: int = 5
    fps: int = 30

    episode_indices: List[int] = dataclasses.field(default_factory=list)
    head_camera_key: Optional[str] = None

    checkpoint_dir: Optional[str] = None
    attn_implementation: str = "flash_attention_2"


def get_train_eval_episodes(
    dataset_path: Path,
    repo_id: str,
    train_ratio: float,
    num_train_episodes: int,
    seed: int,
    lerobot_version: str = "v16",
) -> Tuple[List[int], List[int]]:
    """Generate train/eval episode split using the same logic as training."""

    lerobot_module = _resolve_lerobot_dataset(lerobot_version)
    dataset_meta = lerobot_module.LeRobotDatasetMetadata(
        "lerobot_dataset",
        root=dataset_path / repo_id,
        local_files_only=True,
    )

    epi_num = dataset_meta.total_episodes
    rng = np.random.RandomState(seed)
    total_result = np.arange(epi_num)
    train_choice_idx = rng.choice(epi_num, int(epi_num * train_ratio), replace=False)
    eval_choice_idx = np.setdiff1d(np.arange(len(total_result)), train_choice_idx)
    train_choice = np.sort(total_result[train_choice_idx]).tolist()
    eval_choice = np.sort(total_result[eval_choice_idx]).tolist()

    if num_train_episodes >= len(train_choice):
        train_episodes = train_choice
    else:
        vis_rng = np.random.RandomState(seed + 1000)
        train_episodes = vis_rng.choice(train_choice, size=num_train_episodes, replace=False).tolist()

    return train_episodes, eval_choice


def _try_read_info_json(dataset_root: Path, repo_id: str) -> Dict[str, Any]:
    info_path = dataset_root / repo_id / "meta" / "info.json"
    if not info_path.exists():
        return {}
    with open(info_path, "r") as f:
        return json.load(f)


def load_images_from_video(
    dataset_path: Path,
    repo_id: str,
    episode_idx: int,
    head_camera_key: str,
    *,
    chunks_size: int = 1000,
) -> Optional[List[np.ndarray]]:
    """Prefer reading original frames directly from videos/*.mp4."""

    chunk_idx = episode_idx // chunks_size
    video_path = (
        dataset_path
        / repo_id
        / "videos"
        / f"chunk-{chunk_idx:03d}"
        / head_camera_key
        / f"episode_{episode_idx:06d}.mp4"
    )
    if not video_path.exists():
        return None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logging.warning(f"Failed to open video: {video_path}")
        return None

    images: List[np.ndarray] = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        images.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    cap.release()
    return images or None


def load_original_images(
    *,
    repo_id: str,
    dataset_path: Path,
    episode_idx: int,
    dataset_meta: Any,
    head_camera_key: str,
    lerobot_version: str = "v16",
    chunks_size: int = 1000,
) -> List[np.ndarray]:
    """Load original resolution frames for visualization (prefer video, fallback to per-frame dataset)."""

    images = load_images_from_video(
        dataset_path,
        repo_id,
        episode_idx,
        head_camera_key,
        chunks_size=chunks_size,
    )
    if images is not None:
        return images

    lerobot_module = _resolve_lerobot_dataset(lerobot_version)
    lerobot_dataset = lerobot_module.LeRobotDataset(
        "lerobot_dataset",
        root=dataset_path / repo_id,
        local_files_only=True,
    )

    episode_start = sum(dataset_meta.episodes[i]["length"] for i in range(episode_idx))
    episode_length = dataset_meta.episodes[episode_idx]["length"]

    frames: List[np.ndarray] = []
    for local_idx in tqdm(range(episode_length), desc="Loading original images", leave=False):
        frame_idx = episode_start + local_idx
        data = lerobot_dataset[frame_idx]
        img = data[head_camera_key]

        if hasattr(img, "mode"):
            img = np.array(img)
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        elif img.shape[-1] == 4:
            img = img[..., :3]
        if img.dtype != np.uint8:
            img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)

        frames.append(img)

    return frames


def create_video_with_values(images: List[np.ndarray], values: List[float], output_path: Path, *, fps: int = 10) -> None:
    """Overlay value curve on video, output H.264 encoded mp4."""

    if not images:
        logging.warning("No images to create video")
        return

    h, w, _ = images[0].shape

    # First write to temp file with mp4v, then transcode to H.264 with FFmpeg
    temp_path = output_path.with_suffix(".tmp.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(temp_path), fourcc, fps, (w, h))

    min_val = float(min(values))
    max_val = float(max(values))
    val_range = max_val - min_val if max_val != min_val else 1.0

    scale = h / 480.0
    plot_height = int(300 * scale)
    plot_margin_bottom = int(50 * scale)
    plot_margin_lr = int(80 * scale)
    plot_y_start = h - plot_margin_bottom - plot_height
    plot_y_end = h - plot_margin_bottom
    plot_x_start = plot_margin_lr
    plot_x_end = w - plot_margin_lr
    plot_width = plot_x_end - plot_x_start

    font_scale_small = 0.5 * scale
    font_scale_medium = 0.7 * scale
    font_scale_large = 1.0 * scale

    border_thickness = max(1, int(2 * scale))
    line_thickness = max(1, int(2 * scale))
    line_thickness_thin = max(1, int(1 * scale))
    circle_outer = max(4, int(8 * scale))
    circle_inner = max(3, int(5 * scale))
    text_thickness = max(1, int(2 * scale))
    text_thickness_thin = max(1, int(1 * scale))

    overlay_padding = max(10, int(20 * scale))
    text_padding = max(5, int(10 * scale))
    label_offset = max(40, int(75 * scale))

    num_frames = len(values)
    plot_points: List[Tuple[int, int]] = []
    for i, val in enumerate(values):
        x = (
            plot_x_start + int((i / (num_frames - 1)) * plot_width)
            if num_frames > 1
            else plot_x_start + plot_width // 2
        )
        normalized = (val - min_val) / val_range
        y = plot_y_end - int(normalized * plot_height)
        plot_points.append((x, y))

    font = cv2.FONT_HERSHEY_SIMPLEX
    for idx, (img, value) in enumerate(zip(images, values)):
        frame = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (plot_x_start - overlay_padding, plot_y_start - overlay_padding),
            (plot_x_end + overlay_padding, plot_y_end + overlay_padding),
            (0, 0, 0),
            -1,
        )
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

        cv2.rectangle(
            frame,
            (plot_x_start, plot_y_start),
            (plot_x_end, plot_y_end),
            (255, 255, 255),
            border_thickness,
        )

        for i in range(len(plot_points) - 1):
            if i < idx:
                color, thickness = (255, 255, 255), line_thickness
            elif i == idx:
                color, thickness = (255, 255, 255), line_thickness
            else:
                color, thickness = (150, 150, 150), line_thickness_thin
            cv2.line(frame, plot_points[i], plot_points[i + 1], color, thickness, cv2.LINE_AA)

        if idx < len(plot_points):
            current_point = plot_points[idx]
            cv2.circle(frame, current_point, circle_outer, (0, 255, 255), -1)
            cv2.circle(frame, current_point, circle_inner, (0, 0, 255), -1)
            cv2.line(
                frame,
                (current_point[0], plot_y_start),
                (current_point[0], plot_y_end),
                (0, 255, 255),
                line_thickness_thin,
                cv2.LINE_AA,
            )

        cv2.putText(
            frame,
            f"{max_val:.3f}",
            (plot_x_start - label_offset, plot_y_start + int(5 * scale)),
            font,
            font_scale_small,
            (255, 255, 255),
            text_thickness_thin,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"{min_val:.3f}",
            (plot_x_start - label_offset, plot_y_end),
            font,
            font_scale_small,
            (255, 255, 255),
            text_thickness_thin,
            cv2.LINE_AA,
        )
        mid_val = (max_val + min_val) / 2
        mid_y = (plot_y_start + plot_y_end) // 2
        cv2.putText(
            frame,
            f"{mid_val:.3f}",
            (plot_x_start - label_offset, mid_y),
            font,
            font_scale_small,
            (255, 255, 255),
            text_thickness_thin,
            cv2.LINE_AA,
        )

        text = f"Advantage: {value:.4f}"
        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale_large, text_thickness)
        cv2.rectangle(
            frame,
            (text_padding, text_padding),
            (text_padding * 2 + text_w, text_padding * 2 + text_h + baseline),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            frame,
            text,
            (text_padding + int(5 * scale), text_padding + int(5 * scale) + text_h),
            font,
            font_scale_large,
            (255, 255, 0),
            text_thickness,
            cv2.LINE_AA,
        )

        frame_text = f"Frame: {idx + 1}/{num_frames}"
        (text_w2, text_h2), baseline2 = cv2.getTextSize(frame_text, font, font_scale_medium, text_thickness_thin)
        cv2.rectangle(
            frame,
            (w - text_w2 - text_padding * 2, text_padding),
            (w - text_padding, text_padding * 2 + text_h2 + baseline2),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            frame,
            frame_text,
            (w - text_w2 - text_padding - int(5 * scale), text_padding + int(5 * scale) + text_h2),
            font,
            font_scale_medium,
            (255, 255, 255),
            text_thickness_thin,
            cv2.LINE_AA,
        )

        out.write(frame)

    out.release()

    # Transcode to H.264 using FFmpeg
    ffmpeg_cmd = [
        "ffmpeg", "-y", "-i", str(temp_path),
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-pix_fmt", "yuv420p",
        str(output_path),
    ]
    try:
        subprocess.run(ffmpeg_cmd, check=True, capture_output=True)
        temp_path.unlink()
        logging.info(f"Saved video to {output_path}")
    except subprocess.CalledProcessError as e:
        logging.error(f"FFmpeg failed: {e.stderr.decode()}")
        # Keep temp file as output when transcoding fails
        shutil.move(str(temp_path), str(output_path))
        logging.warning(f"Fallback to mp4v codec: {output_path}")


def _load_adv_model_and_processor(args: Args) -> Tuple[Any, Any]:
    """Load Qwen3AdvModel and processor from checkpoint."""
    from peft import PeftModel
    from transformers import AutoProcessor

    from src.models.rm.qwen3_adv import Qwen3AdvModel

    checkpoint_dir = Path(args.checkpoint_dir or "")
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")

    torch_dtype = torch.bfloat16 if args.attn_implementation == "flash_attention_2" else torch.float32

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device_map = {"": local_rank} if torch.cuda.is_available() else {"": "cpu"}

    adapter_config_path = checkpoint_dir / "adapter_config.json"
    if adapter_config_path.exists():
        base_model_path = checkpoint_dir.parent / "base_model"
        model = Qwen3AdvModel.from_pretrained(
            str(base_model_path),
            device_map=device_map,
            tp_plan=None,
            torch_dtype=torch_dtype,
            attn_implementation=args.attn_implementation,
        )
        model = PeftModel.from_pretrained(model, str(checkpoint_dir), is_trainable=False).merge_and_unload()
    else:
        model = Qwen3AdvModel.from_pretrained(
            checkpoint_dir,
            device_map=device_map,
            tp_plan=None,
            torch_dtype=torch_dtype,
            attn_implementation=args.attn_implementation,
        )

    processor = AutoProcessor.from_pretrained(checkpoint_dir, phase="eval")
    return model, processor


def _get_episode_frames(dataset_meta: Any, episode_idx: int) -> List[int]:
    """Get global frame indices for an episode."""
    episode_start = sum(dataset_meta.episodes[i]["length"] for i in range(episode_idx))
    episode_length = dataset_meta.episodes[episode_idx]["length"]
    return list(range(episode_start, episode_start + episode_length))


def _create_paired_sample(
    first_frame: Dict[str, Any],
    current_frame: Dict[str, Any],
    image_keys: List[str],
) -> Dict[str, Any]:
    """Combine first frame and current frame into a paired sample for qwen3adv.

    Args:
        first_frame: Data dict for the first frame of the episode.
        current_frame: Data dict for the current frame.
        image_keys: List of image keys to stack.

    Returns:
        Paired sample with stacked images (2, C, H, W) for each image key.
    """
    paired = {}

    # Stack images: (C, H, W) + (C, H, W) -> (2, C, H, W)
    for key in image_keys:
        first_img = first_frame[key]
        current_img = current_frame[key]

        # Convert to numpy if needed
        if hasattr(first_img, "numpy"):
            first_img = first_img.numpy()
        if hasattr(current_img, "numpy"):
            current_img = current_img.numpy()

        # Ensure images are in (C, H, W) format
        # If shape[0] not in [1, 3, 4], assume (H, W, C) and transpose to (C, H, W)
        if first_img.ndim == 3 and first_img.shape[0] not in [1, 3, 4]:
            first_img = np.transpose(first_img, (2, 0, 1))  # (H,W,C) -> (C,H,W)
        if current_img.ndim == 3 and current_img.shape[0] not in [1, 3, 4]:
            current_img = np.transpose(current_img, (2, 0, 1))  # (H,W,C) -> (C,H,W)

        paired[key] = np.stack([current_img, first_img], axis=0)  # (2, C, H, W)

    # Copy other fields from current frame
    paired["prompt"] = current_frame.get("prompt", "")
    paired["dataset_name"] = current_frame.get("dataset_name", "")

    return paired


def _predict_advantages_for_trajectory(
    model: Any,
    processor: Any,
    dataset: Any,
    frame_indices: List[int],
    image_keys: List[str],
) -> List[float]:
    """Predict advantage values for each frame in a trajectory.

    For each frame, computes advantage = value(current_frame) - value(first_frame).

    Args:
        model: Qwen3AdvModel instance.
        processor: Qwen3AdvProcessor instance.
        dataset: VlaDataset instance.
        frame_indices: List of global frame indices for the episode.
        image_keys: List of image keys to use.

    Returns:
        List of advantage values for each frame.
    """
    values: List[float] = []
    model.eval()

    # Get the first frame data
    first_frame_idx = frame_indices[0]
    first_frame_data = dataset[first_frame_idx]

    with torch.no_grad():
        for frame_idx in tqdm(frame_indices, desc="Predicting advantages", leave=False):
            current_frame_data = dataset[frame_idx]

            # Create paired sample: [first_frame, current_frame]
            paired_data = _create_paired_sample(first_frame_data, current_frame_data, image_keys)

            # Apply processor transforms
            paired_data = processor.eval_transforms(paired_data)

            # Process through processor
            processed = processor([paired_data])

            # Get image_grid_thw if available
            image_grid_thw = processed.get("image_grid_thw", None)
            if image_grid_thw is not None:
                image_grid_thw = image_grid_thw.to(model.device)

            # Predict advantage
            advantage = model.predict_advantage(
                input_ids=processed["input_ids"].to(model.device),
                pixel_values=processed["pixel_values"].to(model.device),
                attention_mask=processed["attention_mask"].to(model.device),
                image_grid_thw=image_grid_thw,
            )

            if hasattr(advantage, "to"):
                advantage = advantage.to("cpu")
            values.append(float(advantage.item()))

    return values


def _resolve_head_camera_key(args: Args, cfgs: Dict[str, Any], info: Dict[str, Any], processor: Any | None) -> str:
    """Resolve the head camera key from various sources."""
    if args.head_camera_key:
        return args.head_camera_key

    if processor is not None:
        key_mapping = getattr(processor, "key_mapping", None)
        if isinstance(key_mapping, dict):
            images_map = key_mapping.get("images", {})
            if isinstance(images_map, dict):
                key = images_map.get("head")
                if key:
                    return key

    images_map = cfgs.get("processor_kwargs", {}).get("key_mapping", {}).get("images", {})
    if isinstance(images_map, dict) and images_map:
        key = images_map.get("head") or next(iter(images_map.values()))
        if key:
            return key

    features = info.get("features", {}) if isinstance(info, dict) else {}
    if isinstance(features, dict):
        for key in features.keys():
            key_l = key.lower()
            if "head" in key_l and ("rgb" in key_l or "image" in key_l):
                return key
        for key in features.keys():
            key_l = key.lower()
            if "image" in key_l or "rgb" in key_l:
                return key

    return "images_dict.head.rgb"


def main(args: Args) -> None:
    """Main function for advantage visualization."""
    config_path = Path(args.config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(config_path, "r") as f:
        cfgs = yaml.safe_load(f) or {}
        cfgs["deepspeed"] = None

    parser = HfArgumentParser((DataArguments, ModelArguments, CustomTrainingArguments))
    data_args, _, _ = parser.parse_dict(cfgs)

    seed = int(cfgs.get("seed", 42))

    # Load model and processor
    if not args.checkpoint_dir:
        raise ValueError("--checkpoint_dir is required for advantage prediction")
    model, processor = _load_adv_model_and_processor(args)

    # Get image keys from processor
    image_keys = list(processor.key_mapping.get("images", {}).values())

    for robot_dataset in data_args.robot_datasets:
        dataset_name = robot_dataset["dataset_name"]
        dataset_root = Path(robot_dataset["dataset_root"])

        repo_id_list: List[str] = []
        train_ratios: List[float] = []
        for item in robot_dataset["repo_id_list"]:
            if isinstance(item, list):
                repo_id_list.append(item[0])
                train_ratios.append(float(item[1]))
            else:
                repo_id_list.append(item)
                train_ratios.append(1.0)

        for repo_id, train_ratio in zip(repo_id_list, train_ratios):
            dataset_path = dataset_root
            if args.episode_indices:
                train_episodes = args.episode_indices
                eval_episodes: List[int] = []
            else:
                train_episodes, eval_episodes = get_train_eval_episodes(
                    dataset_path,
                    repo_id,
                    train_ratio,
                    args.num_trajectories,
                    seed,
                    robot_dataset["lerobot_version"],
                )

            lerobot_module = _resolve_lerobot_dataset(robot_dataset["lerobot_version"])
            dataset_meta = lerobot_module.LeRobotDatasetMetadata(
                "lerobot_dataset",
                root=dataset_path / repo_id,
                local_files_only=True,
            )

            info = _try_read_info_json(dataset_root, repo_id)
            chunks_size = int(info.get("chunks_size", 1000)) if isinstance(info, dict) else 1000
            head_camera_key = _resolve_head_camera_key(args, cfgs, info, processor)

            # Create VlaDataset for model input
            from src.datasets import VlaDataset

            single_repo_dataset = robot_dataset.copy()
            single_repo_dataset["repo_id_list"] = [[repo_id, 1.0]]
            single_repo_dataset["skip_frames"] = 0
            single_repo_dataset["delta_timestamps"] = {}

            vla_dataset = VlaDataset(
                robot_datasets=[single_repo_dataset],
                seed=seed,
                per_sample_transform=None,  # We apply transforms in _predict_advantages_for_trajectory
                camera_keys_filter=list(processor.key_mapping["images"].values()),
            )

            repo_folder_name = repo_id.split("/")[-2] if "/" in repo_id else repo_id.replace("/", "_")
            for split_name, episodes in (("train", train_episodes), ("eval", eval_episodes)):
                if not episodes:
                    continue

                split_output_dir = output_dir / dataset_name / repo_folder_name / split_name
                split_output_dir.mkdir(parents=True, exist_ok=True)

                for episode_idx in episodes:
                    frame_indices = _get_episode_frames(dataset_meta, episode_idx)
                    values = _predict_advantages_for_trajectory(
                        model,
                        processor,
                        vla_dataset,
                        frame_indices,
                        image_keys,
                    )

                    images = load_original_images(
                        repo_id=repo_id,
                        dataset_path=dataset_path,
                        episode_idx=episode_idx,
                        dataset_meta=dataset_meta,
                        head_camera_key=head_camera_key,
                        lerobot_version=robot_dataset["lerobot_version"],
                        chunks_size=chunks_size,
                    )
                    if not images:
                        logging.warning(f"Skipping episode {episode_idx}: no images loaded")
                        continue

                    if len(images) != len(values):
                        n = min(len(images), len(values))
                        images, values = images[:n], values[:n]

                    video_path = split_output_dir / f"episode_{episode_idx:04d}.mp4"
                    create_video_with_values(images, values, video_path, fps=args.fps)
                    logging.info(
                        f"{dataset_name}/{repo_id}/{split_name}/episode_{episode_idx}: "
                        f"Frames={len(values)} range=[{min(values):.4f}, {max(values):.4f}] mean={np.mean(values):.4f}"
                    )

    logging.info(f"All videos saved to {output_dir}")


if __name__ == "__main__":
    setup_logging(level="info")
    main(tyro.cli(Args))
