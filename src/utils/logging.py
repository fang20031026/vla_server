"""Centralized logging utilities for this repository.

This module provides `setup_logging()` to configure consistent console/file logging
across training, inference, and tool scripts.
"""

from __future__ import annotations

import logging
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from transformers.utils import logging as hf_logging


def _coerce_log_level(level: Union[int, str, None]) -> int:
    if level is None:
        return logging.INFO
    if isinstance(level, int):
        return level
    if isinstance(level, str):
        normalized = level.strip().upper()
        if not normalized:
            return logging.INFO
        if normalized.isdigit():
            return int(normalized)
        name_to_level = {
            "CRITICAL": logging.CRITICAL,
            "ERROR": logging.ERROR,
            "WARNING": logging.WARNING,
            "WARN": logging.WARNING,
            "INFO": logging.INFO,
            "DEBUG": logging.DEBUG,
            "NOTSET": logging.NOTSET,
        }
        resolved = name_to_level.get(normalized)
        if resolved is not None:
            return resolved
    return logging.INFO


@dataclass(frozen=True)
class LoggingPaths:
    log_file: Optional[Path]


class WarningFilter(logging.Filter):
    """Filter known noisy warnings and adjust a few third-party logger levels."""

    def __init__(self) -> None:
        super().__init__()
        self.ignore_patterns = [
            "were disabled as they are not contained",
            "ignore:The video decoding and encoding capabilities of torchvision are deprecated:UserWarning",
        ]

        logging.getLogger("huggingface_hub._snapshot_download").setLevel(logging.ERROR)
        warnings.filterwarnings(
            "ignore",
            category=UserWarning,
            module="torchvision.io._video_deprecation_warning",
        )

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return not any(pattern in message for pattern in self.ignore_patterns)


class RankPrefixStripFilter(logging.Filter):
    """Strip distributed rank prefixes like `[r0]` from log messages."""

    _rank_prefix = re.compile(r"^\s*\[r\d+\]\s*")

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        stripped = self._rank_prefix.sub("", message)
        if stripped != message:
            record.msg = stripped
            record.args = ()
        return True


def setup_logging(
    *,
    log_dir: str | Path | None = None,
    filename: str = "training.log",
    level: int | str | None = None,
    is_main_process: bool | None = None,
    log_to_file: bool | None = None,
) -> LoggingPaths:
    """Configure Python logging with a consistent format across the repo.

    - Always logs to console.
    - Optionally logs to file under `log_dir` (typically main process only).
    - Uses a unified format: level + time + logger name + message.
    """
    resolved_level = _coerce_log_level(level)

    warning_filter = WarningFilter()
    rank_prefix_filter = RankPrefixStripFilter()

    if log_to_file is None:
        log_to_file = bool(is_main_process) if is_main_process is not None else True

    fmt = "%(levelname)-7s %(asctime)s %(name)s: %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    formatter = logging.Formatter(fmt=fmt, datefmt=datefmt)

    root_logger = logging.getLogger()
    root_logger.setLevel(resolved_level)

    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    console_handler = logging.StreamHandler()
    console_handler.setLevel(resolved_level)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(rank_prefix_filter)
    console_handler.addFilter(warning_filter)
    root_logger.addHandler(console_handler)

    log_file: Optional[Path] = None
    if log_dir is not None and log_to_file:
        log_dir_path = Path(log_dir)
        log_dir_path.mkdir(parents=True, exist_ok=True)
        log_file = log_dir_path / filename
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setLevel(resolved_level)
        file_handler.setFormatter(formatter)
        file_handler.addFilter(rank_prefix_filter)
        file_handler.addFilter(warning_filter)
        root_logger.addHandler(file_handler)
        root_logger.info("Logs will be saved to %s", log_file)

    _configure_transformers_logging(resolved_level)

    return LoggingPaths(log_file=log_file)


def init_logging(log_dir: str | Path | None = None) -> LoggingPaths:
    """Backward-compatible alias for the old `init_logging` API."""
    return setup_logging(log_dir=log_dir, level=logging.INFO)


def _configure_transformers_logging(level: int) -> None:
    """Route Transformers logging into the standard Python logging system."""
    hf_logging.disable_default_handler()
    hf_logging.enable_propagation()

    if level <= logging.DEBUG:
        hf_logging.set_verbosity_debug()
    elif level <= logging.INFO:
        hf_logging.set_verbosity_info()
    elif level <= logging.WARNING:
        hf_logging.set_verbosity_warning()
    else:
        hf_logging.set_verbosity_error()
