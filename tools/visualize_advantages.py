"""
Visualize advantages on trajectories.

This script reads pre-computed advantages from dataset parquet files and generates
videos showing the advantage values overlaid on head camera images.
"""
import yaml
import json
import tyro
import logging
import numpy as np
import dataclasses
import cv2
import pyarrow.parquet as pq
from pathlib import Path
from tqdm import tqdm
from typing import List
from transformers import HfArgumentParser

from src.datasets.dataset import _resolve_lerobot_dataset
from src.utils import WarningFilter
from src.trainer import CustomTrainingArguments, DataArguments, ModelArguments

logging.getLogger().addFilter(WarningFilter())


@dataclasses.dataclass
class Args:
    """Arguments for visualizing advantages."""
    # Path to the training configuration YAML file
    config_path: str
    # Output directory for generated videos
    output_dir: str = "./advantage_visualizations"
    # Number of trajectories to sample per dataset
    num_trajectories: int = 5
    # FPS for output video
    fps: int = 10
    # Specific episodes to visualize (optional, overrides num_trajectories)
    episode_indices: List[int] = dataclasses.field(default_factory=list)


def get_train_eval_episodes(dataset_path, repo_id, train_ratio, num_train_episodes, seed, lerobot_version='v16'):
    """Get train and eval episode indices from a dataset.

    This function replicates the exact train/eval split logic from src/datasets/dataset.py
    to ensure consistency with the training data split.

    Args:
        dataset_path: Path to the dataset
        repo_id: Repository ID
        train_ratio: Ratio of episodes to use for training (e.g., 0.95)
        num_train_episodes: Number of training episodes to sample for visualization
        seed: Random seed for reproducible splits (must match training seed)
        lerobot_version: LeRobot version

    Returns:
        Tuple of (train_episodes, eval_episodes) where:
        - train_episodes: sampled training episodes (up to num_train_episodes)
        - eval_episodes: all evaluation episodes
    """
    lerobot_module = _resolve_lerobot_dataset(lerobot_version)
    dataset_meta = lerobot_module.LeRobotDatasetMetadata(
        "lerobot_dataset",
        root=dataset_path / repo_id,
        local_files_only=True
    )

    epi_num = dataset_meta.total_episodes

    # Replicate the exact split logic from dataset.py
    rng = np.random.RandomState(seed)
    total_result = np.arange(epi_num)
    train_choice_idx = rng.choice(epi_num, int(epi_num * train_ratio), replace=False)
    eval_choice_idx = np.setdiff1d(np.arange(len(total_result)), train_choice_idx)
    train_choice = np.sort(total_result[train_choice_idx]).tolist()
    eval_choice = np.sort(total_result[eval_choice_idx]).tolist()

    # Sample training episodes for visualization
    if num_train_episodes >= len(train_choice):
        train_episodes = train_choice
    else:
        # Use a different seed for sampling visualization episodes to avoid correlation
        vis_rng = np.random.RandomState(seed + 1000)
        train_episodes = vis_rng.choice(train_choice, size=num_train_episodes, replace=False).tolist()

    # Use all eval episodes for visualization
    eval_episodes = eval_choice

    return train_episodes, eval_episodes


def load_advantages_from_parquet(dataset_path, repo_id, episode_idx, chunks_size=1000):
    """Load advantage values from parquet file for a specific episode.

    Args:
        dataset_path: Path to dataset root
        repo_id: Repository ID
        episode_idx: Episode index
        chunks_size: Number of episodes per chunk

    Returns:
        List of advantage values, one per frame in the episode
    """
    # Compute chunk index
    chunk_idx = episode_idx // chunks_size

    # Build parquet file path following LeRobot structure:
    # data/chunk-{idx}/episode_{episode:06d}.parquet
    parquet_file = (
        dataset_path / repo_id / "data" /
        f"chunk-{chunk_idx:03d}" /
        f"episode_{episode_idx:06d}.parquet"
    )

    if not parquet_file.exists():
        raise FileNotFoundError(f"Parquet file not found: {parquet_file}")

    # Read parquet file
    table = pq.read_table(parquet_file)

    # Check if advantage column exists
    if 'advantage' not in table.column_names:
        raise ValueError(
            f"Advantage column not found in {parquet_file}. "
            "Please run compute_advantages.py first."
        )

    # Extract advantage column
    advantages = table['advantage'].to_numpy()

    logging.info(f"Loaded {len(advantages)} advantage values from parquet")
    return advantages.tolist()


def load_images_from_video(dataset_path, repo_id, episode_idx, head_camera_key, chunks_size=1000):
    """Load images directly from video file.

    Args:
        dataset_path: Path to dataset root
        repo_id: Repository ID
        episode_idx: Episode index
        head_camera_key: Key for head camera (e.g., 'images_dict.head.rgb')
        chunks_size: Number of episodes per chunk

    Returns:
        List of numpy arrays (H, W, C) in RGB format, or None if video doesn't exist
    """
    # Compute chunk index
    chunk_idx = episode_idx // chunks_size

    # Build video path following LeRobot structure:
    # videos/chunk-{idx}/{camera_key}/episode_{episode:06d}.mp4
    video_path = (
        dataset_path / repo_id / "videos" /
        f"chunk-{chunk_idx:03d}" /
        head_camera_key /
        f"episode_{episode_idx:06d}.mp4"
    )

    if not video_path.exists():
        logging.warning(f"Video not found at: {video_path}")
        return None

    logging.info(f"Loading from video: {video_path}")

    # Read video with OpenCV
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logging.warning(f"Failed to open video: {video_path}")
        return None

    images = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        images.append(frame_rgb)

    cap.release()

    if len(images) == 0:
        logging.warning(f"No frames loaded from video: {video_path}")
        return None

    logging.info(f"Loaded {len(images)} frames from video (resolution: {images[0].shape})")
    return images


def create_video_with_advantages(images, advantages, output_path, fps=10):
    """Create a video with advantage values overlaid as a line plot.

    Args:
        images: List of numpy arrays (H, W, C) in RGB format
        advantages: List of advantage values (one per frame)
        output_path: Path to save the output video
        fps: Frames per second
    """
    if len(images) == 0:
        logging.warning("No images to create video")
        return

    if len(images) != len(advantages):
        raise ValueError(f"Number of images ({len(images)}) != number of advantages ({len(advantages)})")

    # Get frame dimensions
    h, w, c = images[0].shape

    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

    # Get advantage range for normalization
    min_adv = min(advantages)
    max_adv = max(advantages)
    adv_range = max_adv - min_adv if max_adv != min_adv else 1.0

    # Adaptive scaling based on image height (reference: 480p)
    scale = h / 480.0

    # Plot configuration - scaled based on image size
    plot_height = int(300 * scale)  # Height of the plot area
    plot_margin_bottom = int(50 * scale)  # Margin from bottom
    plot_margin_lr = int(80 * scale)  # Left/right margin
    plot_y_start = h - plot_margin_bottom - plot_height
    plot_y_end = h - plot_margin_bottom
    plot_x_start = plot_margin_lr
    plot_x_end = w - plot_margin_lr
    plot_width = plot_x_end - plot_x_start

    # Font sizes scaled
    font_scale_small = 0.5 * scale
    font_scale_medium = 0.7 * scale
    font_scale_large = 1.0 * scale

    # Line and shape sizes scaled
    border_thickness = max(1, int(2 * scale))
    line_thickness = max(1, int(2 * scale))
    line_thickness_thin = max(1, int(1 * scale))
    circle_outer = max(4, int(8 * scale))
    circle_inner = max(3, int(5 * scale))
    text_thickness = max(1, int(2 * scale))
    text_thickness_thin = max(1, int(1 * scale))

    # Margins and paddings scaled
    overlay_padding = max(10, int(20 * scale))
    text_padding = max(5, int(10 * scale))
    label_offset = max(40, int(75 * scale))

    # Prepare normalized advantage values and plot points
    num_frames = len(advantages)
    plot_points = []
    for i, adv in enumerate(advantages):
        # X position: spread across plot width
        x = plot_x_start + int((i / (num_frames - 1)) * plot_width) if num_frames > 1 else plot_x_start + plot_width // 2
        # Y position: inverted (low advantage = bottom, high advantage = top)
        normalized = (adv - min_adv) / adv_range
        y = plot_y_end - int(normalized * plot_height)
        plot_points.append((x, y))

    for idx, (img, advantage) in enumerate(zip(images, advantages)):
        # Convert RGB to BGR for OpenCV
        frame = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        # Create semi-transparent overlay for plot area
        overlay = frame.copy()
        cv2.rectangle(overlay,
                     (plot_x_start - overlay_padding, plot_y_start - overlay_padding),
                     (plot_x_end + overlay_padding, plot_y_end + overlay_padding),
                     (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

        # Draw plot border
        cv2.rectangle(frame,
                     (plot_x_start, plot_y_start),
                     (plot_x_end, plot_y_end),
                     (255, 255, 255), border_thickness)

        # Draw the complete advantage line (past + future)
        for i in range(len(plot_points) - 1):
            # Color based on whether it's past or future
            if i < idx:
                # Past: green line (for positive advantages) or red (for negative)
                color = (0, 255, 0) if advantages[i] >= 0 else (0, 0, 255)
                thickness = line_thickness
            elif i == idx:
                # Current transition
                color = (0, 255, 255)  # Yellow
                thickness = line_thickness
            else:
                # Future: gray dashed-like (thinner, dimmer)
                color = (150, 150, 150)
                thickness = line_thickness_thin

            cv2.line(frame, plot_points[i], plot_points[i + 1], color, thickness, cv2.LINE_AA)

        # Draw current frame marker (highlighted point)
        if idx < len(plot_points):
            current_point = plot_points[idx]
            # Draw outer glow
            cv2.circle(frame, current_point, circle_outer, (0, 255, 255), -1)  # Yellow glow
            # Draw inner point
            cv2.circle(frame, current_point, circle_inner, (0, 0, 255), -1)  # Red center
            # Draw vertical line to show current position
            cv2.line(frame, (current_point[0], plot_y_start),
                    (current_point[0], plot_y_end), (0, 255, 255), line_thickness_thin, cv2.LINE_AA)

        # Draw Y-axis labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        # Max advantage (top)
        cv2.putText(frame, f"{max_adv:.4f}",
                   (plot_x_start - label_offset, plot_y_start + int(5 * scale)),
                   font, font_scale_small, (255, 255, 255), text_thickness_thin, cv2.LINE_AA)
        # Min advantage (bottom)
        cv2.putText(frame, f"{min_adv:.4f}",
                   (plot_x_start - label_offset, plot_y_end),
                   font, font_scale_small, (255, 255, 255), text_thickness_thin, cv2.LINE_AA)
        # Mid advantage
        mid_adv = (max_adv + min_adv) / 2
        mid_y = (plot_y_start + plot_y_end) // 2
        cv2.putText(frame, f"{mid_adv:.4f}",
                   (plot_x_start - label_offset, mid_y),
                   font, font_scale_small, (255, 255, 255), text_thickness_thin, cv2.LINE_AA)

        # Draw current advantage text (top-left corner)
        text = f"Advantage: {advantage:.4f}"
        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale_large, text_thickness)
        # Background
        cv2.rectangle(frame, (text_padding, text_padding),
                     (text_padding * 2 + text_w, text_padding * 2 + text_h + baseline), (0, 0, 0), -1)
        # Text in cyan
        cv2.putText(frame, text, (text_padding + int(5 * scale), text_padding + int(5 * scale) + text_h),
                   font, font_scale_large, (255, 255, 0), text_thickness, cv2.LINE_AA)

        # Draw frame counter (top-right corner)
        frame_text = f"Frame: {idx + 1}/{num_frames}"
        (text_w2, text_h2), baseline2 = cv2.getTextSize(frame_text, font, font_scale_medium, text_thickness_thin)
        cv2.rectangle(frame, (w - text_w2 - text_padding * 2, text_padding),
                     (w - text_padding, text_padding * 2 + text_h2 + baseline2), (0, 0, 0), -1)
        cv2.putText(frame, frame_text, (w - text_w2 - text_padding - int(5 * scale), text_padding + int(5 * scale) + text_h2),
                   font, font_scale_medium, (255, 255, 255), text_thickness_thin, cv2.LINE_AA)

        out.write(frame)

    out.release()
    logging.info(f"Saved video to {output_path}")


def main(args: Args) -> None:
    config_path = Path(args.config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset config
    with open(config_path, "r") as f:
        cfgs = yaml.safe_load(f)
        cfgs['deepspeed'] = None

    parser = HfArgumentParser((DataArguments, ModelArguments, CustomTrainingArguments))
    data_args, _, _ = parser.parse_dict(cfgs)

    # Extract seed from config (default to 42 if not specified)
    seed = cfgs.get('seed', 42)
    logging.info(f"Using seed {seed} for train/eval split (must match training seed)")

    # Process each dataset
    for robot_dataset in data_args.robot_datasets:
        dataset_name = robot_dataset['dataset_name']
        dataset_root = Path(robot_dataset['dataset_root'])

        logging.info(f"\n{'='*60}")
        logging.info(f"Processing dataset: {dataset_name}")
        logging.info(f"{'='*60}")

        # Extract repo_id_list and train_ratios from nested format
        repo_id_list = []
        train_ratios = []
        for item in robot_dataset['repo_id_list']:
            if isinstance(item, list):
                repo_id_list.append(item[0])
                train_ratios.append(item[1])
            else:
                repo_id_list.append(item)
                train_ratios.append(1.0)

        for idx, repo_id in enumerate(repo_id_list):
            logging.info(f"\nRepository: {repo_id}")
            train_ratio = train_ratios[idx]

            # Get episode indices
            dataset_path = dataset_root
            if args.episode_indices:
                # If user specified episodes, use them for both train and eval
                train_episodes = args.episode_indices
                eval_episodes = []
                logging.info(f"Using specified episodes: {train_episodes}")
            else:
                # Get train and eval episodes using the same split as training
                train_episodes, eval_episodes = get_train_eval_episodes(
                    dataset_path,
                    repo_id,
                    train_ratio,
                    args.num_trajectories,
                    seed,
                    robot_dataset['lerobot_version']
                )
                logging.info(f"Train episodes: {len(train_episodes)} total, visualizing {len(train_episodes)} episodes")
                logging.info(f"Eval episodes: {len(eval_episodes)} total, visualizing ALL episodes")

            # Load dataset metadata
            lerobot_module = _resolve_lerobot_dataset(robot_dataset['lerobot_version'])
            dataset_meta = lerobot_module.LeRobotDatasetMetadata(
                "lerobot_dataset",
                root=dataset_path / repo_id,
                local_files_only=True
            )

            # Determine head camera key from dataset
            # Try common patterns
            head_camera_key = None
            info_path = dataset_path / repo_id / "meta" / "info.json"
            if info_path.exists():
                with open(info_path, 'r') as f:
                    info = json.load(f)
                    features = info.get('features', {})
                    # Look for head camera
                    for key in features.keys():
                        if 'head' in key.lower() and 'rgb' in key.lower():
                            head_camera_key = key
                            break
                    # Fallback to first image key
                    if head_camera_key is None:
                        for key in features.keys():
                            if 'image' in key.lower() or 'rgb' in key.lower():
                                head_camera_key = key
                                break

            if head_camera_key is None:
                logging.warning("No head camera key found, using default 'images_dict.head.rgb'")
                head_camera_key = "images_dict.head.rgb"

            logging.info(f"Using camera key: {head_camera_key}")

            # Create subfolder for this repo_id
            # Extract first two parts: "0827_Fold_clothes_s1_19/lerobot_so3_data_30hz" -> "0827_Fold_clothes_s1_19"
            repo_parts = repo_id.split('/')
            if len(repo_parts) >= 1:
                repo_folder_name = repo_parts[0]
            else:
                repo_folder_name = repo_id.replace('/', '_')

            # Process train episodes
            if len(train_episodes) > 0:
                train_output_dir = output_dir / dataset_name / repo_folder_name / "train"
                train_output_dir.mkdir(parents=True, exist_ok=True)
                logging.info(f"\nProcessing TRAIN episodes, saving to: {train_output_dir}")

                for episode_idx in train_episodes:
                    try:
                        logging.info(f"  Processing train episode {episode_idx}...")

                        # Load advantages from parquet
                        advantages = load_advantages_from_parquet(
                            dataset_path,
                            repo_id,
                            episode_idx,
                            chunks_size=1000
                        )

                        # Load images from video
                        images = load_images_from_video(
                            dataset_path,
                            repo_id,
                            episode_idx,
                            head_camera_key,
                            chunks_size=1000
                        )

                        if images is None:
                            logging.warning(f"Skipping episode {episode_idx}: no video found")
                            continue

                        if len(images) != len(advantages):
                            logging.warning(
                                f"Skipping episode {episode_idx}: "
                                f"frame count mismatch (images: {len(images)}, advantages: {len(advantages)})"
                            )
                            continue

                        # Create output video
                        output_video_path = train_output_dir / f"episode_{episode_idx:04d}.mp4"
                        create_video_with_advantages(images, advantages, output_video_path, fps=args.fps)

                        # Log statistics
                        logging.info(f"    Frames: {len(images)}, Advantage range: [{min(advantages):.4f}, {max(advantages):.4f}], Mean: {np.mean(advantages):.4f}")

                    except Exception as e:
                        logging.error(f"Error processing train episode {episode_idx}: {e}")
                        continue

            # Process eval episodes
            if len(eval_episodes) > 0:
                eval_output_dir = output_dir / dataset_name / repo_folder_name / "eval"
                eval_output_dir.mkdir(parents=True, exist_ok=True)
                logging.info(f"\nProcessing EVAL episodes (ALL {len(eval_episodes)} episodes), saving to: {eval_output_dir}")

                for episode_idx in eval_episodes:
                    try:
                        logging.info(f"  Processing eval episode {episode_idx}...")

                        # Load advantages from parquet
                        advantages = load_advantages_from_parquet(
                            dataset_path,
                            repo_id,
                            episode_idx,
                            chunks_size=1000
                        )

                        # Load images from video
                        images = load_images_from_video(
                            dataset_path,
                            repo_id,
                            episode_idx,
                            head_camera_key,
                            chunks_size=1000
                        )

                        if images is None:
                            logging.warning(f"Skipping episode {episode_idx}: no video found")
                            continue

                        if len(images) != len(advantages):
                            logging.warning(
                                f"Skipping episode {episode_idx}: "
                                f"frame count mismatch (images: {len(images)}, advantages: {len(advantages)})"
                            )
                            continue

                        # Create output video
                        output_video_path = eval_output_dir / f"episode_{episode_idx:04d}.mp4"
                        create_video_with_advantages(images, advantages, output_video_path, fps=args.fps)

                        # Log statistics
                        logging.info(f"    Frames: {len(images)}, Advantage range: [{min(advantages):.4f}, {max(advantages):.4f}], Mean: {np.mean(advantages):.4f}")

                    except Exception as e:
                        logging.error(f"Error processing eval episode {episode_idx}: {e}")
                        continue

    logging.info(f"\nAll videos saved to {output_dir}")
    logging.info("Done! Videos saved to " + str(output_dir))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
