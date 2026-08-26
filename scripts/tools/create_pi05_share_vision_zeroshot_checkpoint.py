#!/usr/bin/env python3
"""Create a zero-shot pi05_share_vision wrapper around a regular Pi0.5 checkpoint.

The output checkpoint keeps the original Pi0.5 weights, but changes metadata so
serving loads Pi05ShareVisionModel and initializes the missing latent projector
from the native image projector. No Stage2 weights are added.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any


WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth")


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _copy_or_link_file(src: Path, dst: Path, *, copy_weights: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if src.suffix in WEIGHT_SUFFIXES and not copy_weights:
        os.symlink(src.resolve(), dst)
    else:
        shutil.copy2(src, dst)


def _copy_checkpoint_payload(src_dir: Path, out_dir: Path, *, copy_weights: bool) -> None:
    for item in src_dir.iterdir():
        if item.name == "config.json":
            continue
        dst = out_dir / item.name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst, symlinks=True)
        elif item.is_file() or item.is_symlink():
            _copy_or_link_file(item, dst, copy_weights=copy_weights)


def _convert_model_config(
    config: dict[str, Any],
    *,
    qfae_num_latents: int,
    qfae_latent_dim: int,
    latent_drop_prob: float,
) -> dict[str, Any]:
    converted = dict(config)
    converted["model_type"] = "pi05_share_vision"
    converted["architectures"] = ["Pi05ShareVisionModel"]

    paligemma_config = dict(converted.get("paligemma_config", {}))
    paligemma_config["model_type"] = "pi05_share_vision_paligemma"
    converted["paligemma_config"] = paligemma_config

    action_expert_config = dict(converted.get("action_expert_config", {}))
    action_expert_config["model_type"] = "pi05_share_vision_paligemma"
    converted["action_expert_config"] = action_expert_config

    converted.update(
        {
            "train_mode": "joint",
            "latent_encoder_type": "qfae",
            "latent_encoder_checkpoint_path": None,
            "latent_encoder_kwargs": {
                "latent_dim": int(qfae_latent_dim),
                "num_query_tokens": [int(qfae_num_latents)],
                "num_cameras": 1,
                "siglip_dim": int(qfae_latent_dim),
                "num_patches": 160,
                "num_heads": 12,
                "encoder_depth": 4,
                "decoder_depth": 4,
                "proj_dim": 256,
                "drop_rate": 0.1,
                "attn_drop_rate": 0.1,
                "camera_fusion": "concat",
                "contrastive_camera_mode": "head",
                "with_decoder": True,
            },
            "latent_projector_mode": "copy_projector",
            "latent_drop_prob": float(latent_drop_prob),
            "latent_pre_norm": False,
            "freeze_latent_projector": False,
            "external_camera_index": 3,
            "external_num_cameras": 1,
            "external_remove_image_padding": converted.get("remove_image_padding", [48, 208]),
            "recon_loss_weight": 0.0,
            "contrastive_loss_weight": 0.0,
            "contrastive_temperature": 0.15,
        }
    )
    return converted


def _convert_processor_config(out_dir: Path, args: argparse.Namespace) -> None:
    processor_config_path = out_dir / "processor" / "processor_config.json"
    if not processor_config_path.is_file():
        return
    processor_config = _load_json(processor_config_path)
    processor_config["processor_class"] = "Pi05ShareVisionProcessor"
    processor_config.setdefault("external_camera_key", None)
    processor_config.setdefault("emit_second_view", False)
    processor_config["qfae_num_latents"] = int(args.qfae_num_latents)
    processor_config["qfae_latent_dim"] = int(args.qfae_latent_dim)
    key_mapping = dict(processor_config.get("key_mapping", {}))
    key_mapping.setdefault("qfae_latents", "qfae_latents")
    processor_config["key_mapping"] = key_mapping
    _write_json(processor_config_path, processor_config)


def _write_notes(out_dir: Path, args: argparse.Namespace) -> None:
    note = f"""# Zero-shot latent injection wrapper

This checkpoint is a metadata wrapper for inference only. It does not contain
Stage2-trained latent adapter weights.

- source_pi05_checkpoint: `{Path(args.pi05_checkpoint).resolve()}`
- qfae_num_latents: `{args.qfae_num_latents}`
- qfae_latent_dim: `{args.qfae_latent_dim}`
- model_type: `pi05_share_vision`
- latent_projector_mode: `copy_projector`
- latent_encoder_checkpoint_path: `null`
- no_stage2_training: `true`

Use this directory as `CHECKPOINT_DIR`. Load the independent exported QFAE visual
encoder separately via `ENCODER_DIR` in `scripts/infer/infer_pi05_qfae_encoder.sh`.
"""
    (out_dir / "QFAE_ZERO_SHOT_NOTES.md").write_text(note, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Wrap a regular Pi0.5 checkpoint as pi05_share_vision for zero-shot latent injection."
    )
    parser.add_argument("--pi05-checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--qfae-num-latents", type=int, default=32)
    parser.add_argument("--qfae-latent-dim", type=int, default=1152)
    parser.add_argument("--latent-drop-prob", type=float, default=0.0)
    parser.add_argument(
        "--copy-weights",
        action="store_true",
        help="Copy weight files instead of symlinking them to the source checkpoint.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace output-dir if it already exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    src_dir = args.pi05_checkpoint.expanduser().resolve()
    out_dir = args.output_dir.expanduser().resolve()

    if not (src_dir / "config.json").is_file():
        raise FileNotFoundError(f"Missing source config.json: {src_dir / 'config.json'}")
    if src_dir == out_dir:
        raise ValueError("output-dir must be different from pi05-checkpoint")
    if out_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output directory exists: {out_dir}. Pass --overwrite to replace it.")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    source_config = _load_json(src_dir / "config.json")
    if source_config.get("model_type") != "pi05":
        raise ValueError(
            f"Expected source model_type='pi05', got {source_config.get('model_type')!r}"
        )

    _copy_checkpoint_payload(src_dir, out_dir, copy_weights=args.copy_weights)
    converted_config = _convert_model_config(
        source_config,
        qfae_num_latents=args.qfae_num_latents,
        qfae_latent_dim=args.qfae_latent_dim,
        latent_drop_prob=args.latent_drop_prob,
    )
    _write_json(out_dir / "config.json", converted_config)
    _convert_processor_config(out_dir, args)
    _write_notes(out_dir, args)

    print(f"Created zero-shot pi05_share_vision wrapper: {out_dir}")
    print(f"Source Pi0.5 checkpoint: {src_dir}")
    print(f"QFAE latent shape: ({args.qfae_num_latents}, {args.qfae_latent_dim})")
    print("Weight files were " + ("copied." if args.copy_weights else "symlinked."))


if __name__ == "__main__":
    main()
