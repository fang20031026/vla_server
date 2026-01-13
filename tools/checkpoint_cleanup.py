"""Standalone script to clean up checkpoint directories.

Removes optimizer/scheduler/RNG/DeepSpeed resume states from checkpoints to save disk space,
while keeping inference-related artifacts.

Usage:
    python tools/checkpoint_cleanup.py /path/to/checkpoints/experiment_name
"""

import argparse
import logging
import shutil
from fnmatch import fnmatch
from pathlib import Path
from typing import Sequence, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT_CLEANUP_KEEP_PATTERNS: Tuple[str, ...] = (
    # Core HF model artifacts
    "config.json",
    "generation_config.json",
    "trainer_state.json",
    "latest",
    # Common weight file names (safetensors / bin, sharded or not)
    "model.safetensors",
    "model.safetensors.index.json",
    "model-*.safetensors",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
    "pytorch_model-*.bin",
    # PEFT/LoRA artifacts (small, required to load adapters)
    "adapter_config.json",
    "adapter_model.safetensors",
    "adapter_model.bin",
    "adapter_model.safetensors.index.json",
    "adapter_model-*.safetensors",
    # Repo-specific extras
    "extra_args",
    "processor",
)


def _matches_any(name: str, patterns: Sequence[str]) -> bool:
    """Check if name matches any of the given patterns."""
    return any(fnmatch(name, pat) for pat in patterns)


def cleanup_checkpoint_contents(
    checkpoint_dir: Path,
    *,
    keep_patterns: Sequence[str],
    dry_run: bool = False,
) -> Tuple[int, int]:
    """Remove top-level entries in a checkpoint directory except those matching keep_patterns.

    Args:
        checkpoint_dir: Path to checkpoint directory.
        keep_patterns: Patterns to keep (matched against top-level entry names).
        dry_run: If True, only log what would be deleted without actually deleting.

    Returns:
        Tuple of (deleted_count, kept_count).
    """
    deleted = 0
    kept = 0

    if not checkpoint_dir.exists():
        return deleted, kept
    if not checkpoint_dir.is_dir():
        return deleted, kept

    for child in sorted(checkpoint_dir.iterdir(), key=lambda p: p.name):
        if _matches_any(child.name, keep_patterns):
            kept += 1
            continue

        try:
            if dry_run:
                logger.info("[dry-run] Would delete: %s", child)
            else:
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink(missing_ok=True)
                logger.debug("Deleted: %s", child)
            deleted += 1
        except Exception as e:
            logger.warning("Failed to delete %s: %s", child, e)
            kept += 1

    return deleted, kept


def cleanup_all_checkpoints(
    output_dir: Path,
    *,
    keep_patterns: Sequence[str] = DEFAULT_CHECKPOINT_CLEANUP_KEEP_PATTERNS,
    dry_run: bool = False,
) -> Tuple[int, int]:
    """Clean up all checkpoint directories under output_dir.

    Args:
        output_dir: Path to the experiment output directory.
        keep_patterns: Patterns to keep in each checkpoint.
        dry_run: If True, only log what would be deleted without actually deleting.

    Returns:
        Tuple of (total_deleted, total_kept).
    """
    if not output_dir.exists():
        logger.error("Output directory not found: %s", output_dir)
        return 0, 0

    checkpoint_dirs = [
        p for p in output_dir.iterdir()
        if p.is_dir() and p.name.startswith("checkpoint-")
    ]

    if not checkpoint_dirs:
        logger.info("No checkpoint directories found under %s", output_dir)
        return 0, 0

    def _sort_key(path: Path) -> Tuple[int, str]:
        try:
            return (int(path.name.split("-", maxsplit=1)[1]), path.name)
        except Exception:
            return (10**18, path.name)

    checkpoint_dirs = sorted(checkpoint_dirs, key=_sort_key)
    logger.info("Found %d checkpoint directories to clean", len(checkpoint_dirs))

    deleted_total = 0
    kept_total = 0

    for checkpoint_dir in checkpoint_dirs:
        logger.info("Processing: %s", checkpoint_dir.name)
        deleted, kept = cleanup_checkpoint_contents(
            checkpoint_dir,
            keep_patterns=keep_patterns,
            dry_run=dry_run,
        )
        deleted_total += deleted
        kept_total += kept
        if deleted > 0 or kept > 0:
            logger.info("  -> deleted=%d, kept=%d", deleted, kept)

    return deleted_total, kept_total


def parse_args():
    parser = argparse.ArgumentParser(
        description="Clean up checkpoint directories to save disk space.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Clean checkpoints in an experiment directory
    python tools/checkpoint_cleanup.py /path/to/checkpoints/experiment_name

    # Dry run (preview what would be deleted)
    python tools/checkpoint_cleanup.py /path/to/checkpoints/experiment_name --dry-run

    # Add extra patterns to keep
    python tools/checkpoint_cleanup.py /path/to/checkpoints/experiment_name --keep "*.txt" --keep "custom_file.json"
        """,
    )
    parser.add_argument(
        "output_dir",
        type=str,
        help="Path to the experiment output directory containing checkpoint-* subdirectories.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only log what would be deleted without actually deleting.",
    )
    parser.add_argument(
        "--keep",
        action="append",
        default=[],
        help="Additional patterns to keep (can be specified multiple times).",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging (show each deleted file).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    output_dir = Path(args.output_dir)

    keep_patterns = list(DEFAULT_CHECKPOINT_CLEANUP_KEEP_PATTERNS)
    if args.keep:
        keep_patterns.extend(args.keep)
        logger.info("Additional keep patterns: %s", args.keep)

    if args.dry_run:
        logger.info("=== DRY RUN MODE (no files will be deleted) ===")

    logger.info("Cleaning checkpoints in: %s", output_dir)
    logger.info("Keep patterns: %s", keep_patterns)

    deleted_total, kept_total = cleanup_all_checkpoints(
        output_dir,
        keep_patterns=keep_patterns,
        dry_run=args.dry_run,
    )

    logger.info("=" * 50)
    logger.info("Cleanup complete: deleted=%d, kept=%d", deleted_total, kept_total)

    if args.dry_run:
        logger.info("(This was a dry run, no files were actually deleted)")


if __name__ == "__main__":
    main()
