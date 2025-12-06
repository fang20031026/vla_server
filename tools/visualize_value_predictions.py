"""
Visualize value predictions on trajectories.

This script loads a value model and generates videos showing the predicted values
for randomly sampled trajectories from the dataset.
"""
import yaml
import json
import tyro
import torch
import logging
import numpy as np
import dataclasses
import cv2
from pathlib import Path
from tqdm import tqdm
from typing import List
from transformers import HfArgumentParser

from src.datasets import VlaDataset
from src.datasets.dataset import _resolve_lerobot_dataset
from src.utils import WarningFilter
from src.trainer import create_processor, CustomTrainingArguments, DataArguments, ModelArguments
from src.models.rm.pi06_value import Pi06ValueModel

logging.getLogger().addFilter(WarningFilter())


@dataclasses.dataclass
class Args:
    """Arguments for visualizing value predictions."""
    # Path to the checkpoint directory of the pretrained value model
    checkpoint_dir: str
    # Path to the training configuration YAML file
    config_path: str
    # Output directory for generated videos
    output_dir: str = "./value_visualizations"
    # Number of trajectories to sample per dataset
    num_trajectories: int = 5
    # Attention implementation
    attn_implementation: str = "flash_attention_2"
    # Use expectation (soft selection) vs argmax (hard selection)
    use_expectation: bool = True
    # FPS for output video
    fps: int = 10


def get_random_episodes(dataset_path, repo_id, num_episodes, lerobot_version='v16'):
    """Get random episode indices from a dataset."""
    lerobot_module = _resolve_lerobot_dataset(lerobot_version)
    dataset_meta = lerobot_module.LeRobotDatasetMetadata(
        "lerobot_dataset",
        root=dataset_path / repo_id,
        local_files_only=True
    )

    total_episodes = dataset_meta.total_episodes
    if num_episodes >= total_episodes:
        return list(range(total_episodes))

    # Random sample
    rng = np.random.RandomState(42)
    return rng.choice(total_episodes, size=num_episodes, replace=False).tolist()


def get_episode_frames(dataset, episode_idx, dataset_meta):
    """Get all frame indices for a specific episode."""
    episode_start = sum(dataset_meta.episodes[i]['length'] for i in range(episode_idx))
    episode_length = dataset_meta.episodes[episode_idx]['length']
    return list(range(episode_start, episode_start + episode_length))


def predict_values_for_trajectory(model, processor, dataset, frame_indices, use_expectation=True):
    """Predict values for all frames in a trajectory.

    Note: Uses processed (resized) images for value prediction only.
    """
    values = []

    model.eval()
    with torch.no_grad():
        for frame_idx in tqdm(frame_indices, desc="Predicting values", leave=False):
            # Get single frame
            data = dataset[frame_idx]

            # Process through processor
            batch = [data]
            processed = processor(batch)

            # Predict value
            value = model.predict_value(
                input_ids=processed['input_ids'].to(model.device),
                pixel_values=processed['pixel_values'].to(model.device),
                attention_mask=processed['attention_mask'].to(model.device),
                return_normalized=True,
                use_expectation=use_expectation,
            )

            values.append(value.item())

    return values


def load_images_from_video(dataset_path, repo_id, episode_idx, head_camera_key, chunks_size=1000):
    """Load images directly from video file (much faster than frame-by-frame).

    Args:
        dataset_path: Path to dataset root
        repo_id: Repository ID
        episode_idx: Episode index
        head_camera_key: Key for head camera (e.g., 'observation.images.top')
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
        logging.debug(f"Video not found at: {video_path}")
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


def load_original_images(repo_id, dataset_path, episode_idx, dataset_meta, head_camera_key, lerobot_version='v16'):
    """Load original high-resolution images.

    First tries to load from video file (fast), falls back to loading from dataset (slow).

    Args:
        repo_id: Repository ID
        dataset_path: Path to dataset root
        episode_idx: Episode index
        dataset_meta: Dataset metadata
        head_camera_key: Key for head camera in dataset
        lerobot_version: LeRobot version

    Returns:
        List of numpy arrays (H, W, C) in RGB format with original resolution
    """
    # Try to load from video first (much faster!)
    images = load_images_from_video(
        dataset_path,
        repo_id,
        episode_idx,
        head_camera_key,
        chunks_size=1000  # Default LeRobot chunk size
    )

    if images is not None:
        return images

    # Fallback: load from dataset frame-by-frame (slower)
    logging.info("Video not found, loading frames from dataset (slower)...")
    lerobot_module = _resolve_lerobot_dataset(lerobot_version)

    # Load the raw dataset without any transforms
    lerobot_dataset = lerobot_module.LeRobotDataset(
        "lerobot_dataset",
        root=dataset_path / repo_id,
        local_files_only=True,
    )

    # Get frame indices for this episode
    episode_start = sum(dataset_meta.episodes[i]['length'] for i in range(episode_idx))
    episode_length = dataset_meta.episodes[episode_idx]['length']

    images = []
    for local_idx in tqdm(range(episode_length), desc="Loading original images", leave=False):
        frame_idx = episode_start + local_idx
        data = lerobot_dataset[frame_idx]

        # Get head camera image (should be PIL Image or numpy array with original resolution)
        img = data[head_camera_key]

        # Convert to numpy array if PIL Image
        if hasattr(img, 'mode'):  # PIL Image
            img = np.array(img)

        # Ensure RGB format
        if img.ndim == 2:  # Grayscale
            img = np.stack([img, img, img], axis=-1)
        elif img.shape[-1] == 4:  # RGBA
            img = img[..., :3]

        # Ensure uint8 format
        if img.dtype != np.uint8:
            if img.max() <= 1.0:
                img = (img * 255).astype(np.uint8)
            else:
                img = img.astype(np.uint8)

        images.append(img)

    return images


def create_video_with_values(images, values, output_path, fps=10):
    """Create a video with value predictions overlaid as a line plot.

    Args:
        images: List of numpy arrays (H, W, C) in RGB format
        values: List of predicted values (one per frame)
        output_path: Path to save the output video
        fps: Frames per second
    """
    if len(images) == 0:
        logging.warning("No images to create video")
        return

    # Get frame dimensions
    h, w, c = images[0].shape

    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

    # Get value range for normalization
    min_val = min(values)
    max_val = max(values)
    val_range = max_val - min_val if max_val != min_val else 1.0

    # Plot configuration
    plot_height = 300  # Height of the plot area
    plot_margin_bottom = 50  # Margin from bottom
    plot_margin_lr = 80  # Left/right margin
    plot_y_start = h - plot_margin_bottom - plot_height
    plot_y_end = h - plot_margin_bottom
    plot_x_start = plot_margin_lr
    plot_x_end = w - plot_margin_lr
    plot_width = plot_x_end - plot_x_start

    # Prepare normalized values and plot points
    num_frames = len(values)
    plot_points = []
    for i, val in enumerate(values):
        # X position: spread across plot width
        x = plot_x_start + int((i / (num_frames - 1)) * plot_width) if num_frames > 1 else plot_x_start + plot_width // 2
        # Y position: inverted (low value = bottom, high value = top)
        normalized = (val - min_val) / val_range
        y = plot_y_end - int(normalized * plot_height)
        plot_points.append((x, y))

    for idx, (img, value) in enumerate(zip(images, values)):
        # Convert RGB to BGR for OpenCV
        frame = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        # Create semi-transparent overlay for plot area
        overlay = frame.copy()
        cv2.rectangle(overlay,
                     (plot_x_start - 20, plot_y_start - 20),
                     (plot_x_end + 20, plot_y_end + 20),
                     (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

        # Draw plot border
        cv2.rectangle(frame,
                     (plot_x_start, plot_y_start),
                     (plot_x_end, plot_y_end),
                     (255, 255, 255), 2)

        # Draw the complete value line (past + future)
        for i in range(len(plot_points) - 1):
            # Color based on whether it's past or future
            if i < idx:
                # Past: white line
                color = (255, 255, 255)
                thickness = 2
            elif i == idx:
                # Current transition: gradient
                color = (255, 255, 255)
                thickness = 2
            else:
                # Future: gray dashed-like (thinner, dimmer)
                color = (150, 150, 150)
                thickness = 1

            cv2.line(frame, plot_points[i], plot_points[i + 1], color, thickness, cv2.LINE_AA)

        # Draw current frame marker (highlighted point)
        if idx < len(plot_points):
            current_point = plot_points[idx]
            # Draw outer glow
            cv2.circle(frame, current_point, 8, (0, 255, 255), -1)  # Yellow glow
            # Draw inner point
            cv2.circle(frame, current_point, 5, (0, 0, 255), -1)  # Red center
            # Draw vertical line to show current position
            cv2.line(frame, (current_point[0], plot_y_start),
                    (current_point[0], plot_y_end), (0, 255, 255), 1, cv2.LINE_AA)

        # Draw Y-axis labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        # Max value (top)
        cv2.putText(frame, f"{max_val:.3f}",
                   (plot_x_start - 75, plot_y_start + 5),
                   font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
        # Min value (bottom)
        cv2.putText(frame, f"{min_val:.3f}",
                   (plot_x_start - 75, plot_y_end),
                   font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
        # Mid value
        mid_val = (max_val + min_val) / 2
        mid_y = (plot_y_start + plot_y_end) // 2
        cv2.putText(frame, f"{mid_val:.3f}",
                   (plot_x_start - 75, mid_y),
                   font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

        # Draw current value text (top-left corner)
        text = f"Value: {value:.4f}"
        font_scale_large = 1.0
        thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale_large, thickness)
        # Background
        cv2.rectangle(frame, (10, 10), (20 + text_w, 20 + text_h + baseline), (0, 0, 0), -1)
        # Text in cyan
        cv2.putText(frame, text, (15, 15 + text_h), font, font_scale_large, (255, 255, 0), thickness, cv2.LINE_AA)

        # Draw frame counter (top-right corner)
        frame_text = f"Frame: {idx + 1}/{num_frames}"
        (text_w2, text_h2), baseline2 = cv2.getTextSize(frame_text, font, 0.7, 1)
        cv2.rectangle(frame, (w - text_w2 - 20, 10), (w - 10, 20 + text_h2 + baseline2), (0, 0, 0), -1)
        cv2.putText(frame, frame_text, (w - text_w2 - 15, 15 + text_h2), font, 0.7, (255, 255, 255), 1, cv2.LINE_AA)

        out.write(frame)

    out.release()
    logging.info(f"Saved video to {output_path}")


def main(args: Args) -> None:
    checkpoint_dir = Path(args.checkpoint_dir)
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")

    config_path = Path(args.config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    logging.info("Loading model...")
    if args.attn_implementation == "flash_attention_2":
        torch_dtype = torch.bfloat16
    else:
        torch_dtype = torch.float32

    model = Pi06ValueModel.from_pretrained(
        checkpoint_dir,
        device_map="auto",
        torch_dtype=torch_dtype,
        attn_implementation=args.attn_implementation,
    )

    # Load processor
    with open(Path(checkpoint_dir) / "extra_args" / "config.json", "r") as f:
        extra_args = json.load(f)
        processor_args = extra_args["processor_args"] if extra_args["processor_args"] is not None else {}

    logging.info("Creating processor...")
    processor_args["phase"] = "eval"
    processor_args["normalization_base_path"] = Path(checkpoint_dir) / "extra_args" / "assets"
    processor = create_processor(model_type=model.config.model_type, **processor_args)

    # Load dataset config
    with open(config_path, "r") as f:
        cfgs = yaml.safe_load(f)
        cfgs['deepspeed'] = None

    parser = HfArgumentParser((DataArguments, ModelArguments, CustomTrainingArguments))
    data_args, _, _ = parser.parse_dict(cfgs)

    # Process each dataset
    for robot_dataset in data_args.robot_datasets:
        dataset_name = robot_dataset['dataset_name']
        dataset_root = Path(robot_dataset['dataset_root'])

        logging.info(f"\n{'='*60}")
        logging.info(f"Processing dataset: {dataset_name}")
        logging.info(f"{'='*60}")

        # Extract repo_id_list and train_ratios from nested format
        repo_id_list = []
        for item in robot_dataset['repo_id_list']:
            if isinstance(item, list):
                repo_id_list.append(item[0])
            else:
                repo_id_list.append(item)


        for repo_id in repo_id_list:
            logging.info(f"\nRepository: {repo_id}")

            # Get random episodes
            dataset_path = dataset_root
            episode_indices = get_random_episodes(
                dataset_path,
                repo_id,
                args.num_trajectories,
                robot_dataset['lerobot_version']
            )

            logging.info(f"Selected episodes: {episode_indices}")

            # Load dataset metadata
            lerobot_module = _resolve_lerobot_dataset(robot_dataset['lerobot_version'])
            dataset_meta = lerobot_module.LeRobotDatasetMetadata(
                "lerobot_dataset",
                root=dataset_path / repo_id,
                local_files_only=True
            )

            # Create dataset for this repo (without delta_timestamps)
            single_repo_dataset = robot_dataset.copy()
            single_repo_dataset['repo_id_list'] = [[repo_id, 1.0]] 
            single_repo_dataset['skip_frames'] = 0
            single_repo_dataset['delta_timestamps'] = {}  # No multi-frame

            vla_dataset = VlaDataset(
                robot_datasets=[single_repo_dataset],
                seed=42,
                per_sample_transform=processor.input_transforms,
                camera_keys_filter=processor.key_mapping['images'].values()
            )

            # Get head camera key
            head_camera_key = processor.key_mapping['images'].get('head', None)
            if head_camera_key is None:
                logging.warning("No 'head' camera found in key_mapping, skipping")
                continue

            # Create subfolder for this repo_id
            # Extract first two parts: "pi0_shovel_popcorn/11192250_001/lerobot_so3_data_30hz" -> "pi0_shovel_popcorn_11192250_001"
            repo_parts = repo_id.split('/')
            if len(repo_parts) >= 2:
                repo_folder_name = '_'.join(repo_parts[:2])
            else:
                repo_folder_name = repo_id.replace('/', '_')

            repo_output_dir = output_dir / repo_folder_name
            repo_output_dir.mkdir(parents=True, exist_ok=True)
            logging.info(f"Saving videos to: {repo_output_dir}")

            # Process each episode
            for episode_idx in episode_indices:
                logging.info(f"\nProcessing episode {episode_idx}...")

                # Get frame indices for this episode
                frame_indices = get_episode_frames(vla_dataset, episode_idx, dataset_meta)

                # Predict values for all frames (uses resized images internally)
                values = predict_values_for_trajectory(
                    model, processor, vla_dataset, frame_indices, args.use_expectation
                )

                # Load ORIGINAL high-resolution images for visualization
                images = load_original_images(
                    repo_id=repo_id,
                    dataset_path=dataset_path,
                    episode_idx=episode_idx,
                    dataset_meta=dataset_meta,
                    head_camera_key=head_camera_key,
                    lerobot_version=robot_dataset['lerobot_version']
                )

                # Create video in repo subfolder
                video_filename = f"episode_{episode_idx:04d}.mp4"
                video_path = repo_output_dir / video_filename

                create_video_with_values(images, values, video_path, fps=args.fps)

                # Log statistics
                logging.info(f"Episode {episode_idx} statistics:")
                logging.info(f"  Frames: {len(values)}")
                logging.info(f"  Value range: [{min(values):.4f}, {max(values):.4f}]")
                logging.info(f"  Mean value: {np.mean(values):.4f}")

    logging.info(f"\nAll videos saved to {output_dir}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
