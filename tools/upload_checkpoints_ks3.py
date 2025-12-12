#!/usr/bin/env python3
import os
import sys
import argparse
import logging
import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional
import tempfile

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Upload checkpoints/<task_name> directory from KPFS to KS3 (S3-compatible).\n"
        )
    )
    parser.add_argument(
        "--base_dir",
        default="/kpfs-regular/xavier/code/checkpoints",
        help=(
            "Base directory that points to checkpoints root (default: /kpfs-regular/xavier/code/checkpoints)"
        ),
    )
    parser.add_argument(
        "--ks3util",
        default="/kpfs-regular/xavier/code/checkpoints/ks3util",
        help="Absolute path to ks3util binary",
    )
    parser.add_argument(
        "--config_file",
        default="/kpfs-regular/xavier/.ks3utilconfig",
        help="Path to ks3util config file (for --config-file)",
    )
    parser.add_argument(
        "--dst_prefix",
        default="ks3://stardust/ks3-regular/xavier/checkpoints",
        help="Destination ks3 URL prefix, e.g., ks3://stardust/ks3-regular/user/checkpoints",
    )
    parser.add_argument(
        "--task_name",
        required=True,
        help="Name of task (subdir under checkpoints)",
    )
    parser.add_argument(
        "--steps",
        default=None,
        help="Steps to upload (default: all steps)",
    )

    return parser.parse_args()


def init_logger() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(asctime)s %(message)s",
    )



def find_task_dir(base_dir: Path, task_name: str) -> Path:
    # base_dir is the checkpoints root
    candidate = base_dir / task_name
    if candidate.exists() and candidate.is_dir():
        return candidate
    raise FileNotFoundError(
        f"Could not find '{candidate}'. Check --base_dir or --task_name."
    )


def list_checkpoint_steps(task_dir: Path) -> list[int]:
    steps: list[int] = []
    if not task_dir.exists():
        return steps
    pat = re.compile(r"^checkpoint-(\d+)$")
    for p in task_dir.iterdir():
        if p.is_dir():
            m = pat.match(p.name)
            if m:
                try:
                    steps.append(int(m.group(1)))
                except ValueError:
                    pass
    steps.sort()
    return steps


def parse_steps_arg(steps_arg: Optional[str], task_dir: Path) -> Optional[list[int]]:
    if steps_arg is None:
        return None
    s = steps_arg.strip().lower()
    if s == "" or s == "all":
        return None
    available = list_checkpoint_steps(task_dir)
    if s == "latest":
        return [available[-1]] if available else []
    # comma-separated integers
    result: list[int] = []
    for tok in re.split(r"[,\s]+", s):
        if not tok:
            continue
        try:
            val = int(tok)
            result.append(val)
        except ValueError:
            raise ValueError(f"Invalid step token: '{tok}'. Use comma-separated integers or 'latest'.")
    # filter to those that exist
    exist_set = set(available)
    filtered = [x for x in result if x in exist_set]
    missing = [x for x in result if x not in exist_set]
    if missing:
        logging.warning("Some steps not found under %s: %s (available: %s)", task_dir, missing, available)
    return filtered


def _ensure_executable(p: Path) -> None:
    if not p.exists():
        raise FileNotFoundError(f"ks3util not found: {p}")
    if not os.access(str(p), os.X_OK):
        raise PermissionError(f"ks3util not executable: {p}")

def iter_files(root: Path):
    for p in root.rglob("*"):
        if p.is_file():
            yield p


def _selected_paths(checkpoint_dir: Path) -> list[Path]:
    paths: list[Path] = []
    # exact files
    for name in [
        "config.json",
        "processor",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    ]:
        p = checkpoint_dir / name
        if p.exists():
            paths.append(p)

    # weight files: *.safetensors or *.bin (top-level only)
    for p in checkpoint_dir.iterdir():
        if p.is_file() and (p.suffix in [".safetensors", ".bin"]):
            # exclude non-weight bins like training_args.bin
            if p.name == "training_args.bin":
                continue
            paths.append(p)

    # data_args directory
    extra_args_dir = checkpoint_dir / "extra_args"
    if extra_args_dir.exists() and extra_args_dir.is_dir():
        paths.append(extra_args_dir)

    # de-duplicate
    uniq: list[Path] = []
    seen = set()
    for p in paths:
        if p not in seen:
            uniq.append(p)
            seen.add(p)
    return uniq


def upload_selected(ks3util: Path, config_file: Path, checkpoint_dir: Path, dst_prefix: str) -> None:
    items = _selected_paths(checkpoint_dir)
    if not items:
        logging.warning("No selected items to upload in %s", checkpoint_dir)
        return

    tmp_work_dir = Path("/tmp/ks3util_work")
    tmp_work_dir.mkdir(parents=True, exist_ok=True)

    for src in items:
        dst = f"{dst_prefix}/{src.name}"
        if src.is_dir():
            cmd = [str(ks3util), "--config-file", str(config_file), "cp", "-r", str(src), dst]
        else:
            cmd = [str(ks3util), "--config-file", str(config_file), "cp", str(src), dst]
        logging.info("Running: %s", " ".join(cmd))
        try:
            subprocess.run(cmd, check=True, cwd=str(tmp_work_dir))
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"ks3util cp failed (code={e.returncode}): {' '.join(cmd)}") from e


def main() -> None:
    init_logger()
    args = parse_args()

    base_dir = Path(args.base_dir)
    task_dir = find_task_dir(base_dir, args.task_name)
    logging.info("Found task_dir: %s", task_dir)

    ks3util_path = Path(args.ks3util)
    _ensure_executable(ks3util_path)
    config_file = Path(args.config_file)
    if not config_file.exists():
        raise FileNotFoundError(f"config_file not found: {config_file}")

    dst_root = args.dst_prefix.rstrip("/")
    s3_prefix = f"{dst_root}/{args.task_name}"
    # Ensure target prefix exists (mounted path)
    os.makedirs(s3_prefix, exist_ok=True)
    
    steps = parse_steps_arg(getattr(args, "steps", None), task_dir)
    if steps is None:
        upload_selected(ks3util_path, config_file, task_dir, s3_prefix)
    else:
        if not steps:
            raise RuntimeError(f"No checkpoint steps to upload under {task_dir}")
        for step in steps:
            step_dir = task_dir / f"checkpoint-{step}"
            if not step_dir.exists():
                logging.warning("Skip missing %s", step_dir)
                continue
            logging.info("Uploading step %s", step)
            upload_selected(ks3util_path, config_file, step_dir, f"{s3_prefix}/checkpoint-{step}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.exception("Upload failed: %s", e)
        sys.exit(1)


