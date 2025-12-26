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
from typing import Dict, Any
from peft import PeftModel
from transformers import HfArgumentParser, AutoProcessor

from src.datasets import VlaDataset
from src.datasets.dataset import _resolve_lerobot_dataset
from src.utils import WarningFilter
from src.trainer import CustomTrainingArguments, DataArguments, ModelArguments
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
                     (plot_x_start - overlay_padding, plot_y_start - overlay_padding),
                     (plot_x_end + overlay_padding, plot_y_end + overlay_padding),
                     (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

        # Draw plot border
        cv2.rectangle(frame,
                     (plot_x_start, plot_y_start),
                     (plot_x_end, plot_y_end),
                     (255, 255, 255), border_thickness)

        # Draw the complete value line (past + future)
        for i in range(len(plot_points) - 1):
            # Color based on whether it's past or future
            if i < idx:
                # Past: white line
                color = (255, 255, 255)
                thickness = line_thickness
            elif i == idx:
                # Current transition: gradient
                color = (255, 255, 255)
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
        # Max value (top)
        cv2.putText(frame, f"{max_val:.3f}",
                   (plot_x_start - label_offset, plot_y_start + int(5 * scale)),
                   font, font_scale_small, (255, 255, 255), text_thickness_thin, cv2.LINE_AA)
        # Min value (bottom)
        cv2.putText(frame, f"{min_val:.3f}",
                   (plot_x_start - label_offset, plot_y_end),
                   font, font_scale_small, (255, 255, 255), text_thickness_thin, cv2.LINE_AA)
        # Mid value
        mid_val = (max_val + min_val) / 2
        mid_y = (plot_y_start + plot_y_end) // 2
        cv2.putText(frame, f"{mid_val:.3f}",
                   (plot_x_start - label_offset, mid_y),
                   font, font_scale_small, (255, 255, 255), text_thickness_thin, cv2.LINE_AA)

        # Draw current value text (top-left corner)
        text = f"Value: {value:.4f}"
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

    adapter_config_path = checkpoint_dir / "adapter_config.json"
    if adapter_config_path.exists():
        logging.info("Detected LoRA checkpoint for value model")

        # Load base model from ../base_model (relative to checkpoint)
        base_model_path = checkpoint_dir.parent / "base_model"

        if not base_model_path.exists():
            raise FileNotFoundError(
                f"Base model not found at: {base_model_path}\n"
                f"When using LoRA checkpoints, base model should be saved at output_dir/base_model"
            )

        logging.info(f"Loading base value model from {base_model_path}")
        model = Pi06ValueModel.from_pretrained(
            str(base_model_path),
            device_map="auto",
            torch_dtype=torch_dtype,
            attn_implementation=args.attn_implementation,
        )

        # Load LoRA adapter
        logging.info(f"Loading LoRA adapter from {checkpoint_dir}")
        model = PeftModel.from_pretrained(
            model,
            str(checkpoint_dir),
            is_trainable=False
        )

        # Merge for inference
        logging.info("Merging LoRA weights...")
        model = model.merge_and_unload()
        logging.info("LoRA value model loaded and merged")
    else:
        # Regular checkpoint
        model = Pi06ValueModel.from_pretrained(
            checkpoint_dir,
            device_map="auto",
            torch_dtype=torch_dtype,
            attn_implementation=args.attn_implementation,
        )

    # Load processor
    logging.info(f"Loading processor...")
    processor_args: Dict[str, Any] = {}
    processor_args["phase"] = "eval"
    processor = AutoProcessor.from_pretrained(checkpoint_dir, **processor_args)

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

            # Get train and eval episodes using the same split as training
            dataset_path = dataset_root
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

            # Create dataset for this repo (without delta_timestamps)
            single_repo_dataset = robot_dataset.copy()
            single_repo_dataset['repo_id_list'] = [[repo_id, 1.0]]
            single_repo_dataset['skip_frames'] = 0
            single_repo_dataset['delta_timestamps'] = {}  # No multi-frame

            vla_dataset = VlaDataset(
                robot_datasets=[single_repo_dataset],
                seed=seed,
                per_sample_transform=processor.input_transforms,
                camera_keys_filter=processor.key_mapping['images'].values()
            )

            # Get head camera key
            head_camera_key = processor.key_mapping['images'].get('head', None)
            if head_camera_key is None:
                logging.warning("No 'head' camera found in key_mapping, skipping")
                continue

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
                    logging.info(f"  Processing train episode {episode_idx}...")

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

                    # Create video
                    video_filename = f"episode_{episode_idx:04d}.mp4"
                    video_path = train_output_dir / video_filename

                    create_video_with_values(images, values, video_path, fps=args.fps)

                    # Log statistics
                    logging.info(f"    Frames: {len(values)}, Value range: [{min(values):.4f}, {max(values):.4f}], Mean: {np.mean(values):.4f}")

            # Process eval episodes
            if len(eval_episodes) > 0:
                eval_output_dir = output_dir / dataset_name / repo_folder_name / "eval"
                eval_output_dir.mkdir(parents=True, exist_ok=True)
                logging.info(f"\nProcessing EVAL episodes (ALL {len(eval_episodes)} episodes), saving to: {eval_output_dir}")

                for episode_idx in eval_episodes:
                    logging.info(f"  Processing eval episode {episode_idx}...")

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

                    # Create video
                    video_filename = f"episode_{episode_idx:04d}.mp4"
                    video_path = eval_output_dir / video_filename

                    create_video_with_values(images, values, video_path, fps=args.fps)

                    # Log statistics
                    logging.info(f"    Frames: {len(values)}, Value range: [{min(values):.4f}, {max(values):.4f}], Mean: {np.mean(values):.4f}")

    logging.info(f"\nAll videos saved to {output_dir}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
