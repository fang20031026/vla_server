"""Read deployment components directly from a local Stage-B v2 checkpoint."""
from __future__ import annotations

import json
from pathlib import Path

from safetensors import safe_open


def read_config(checkpoint):
    root = Path(checkpoint).expanduser().resolve()
    config = json.loads((root / "config.json").read_text())
    if config.get("model_type") != "pi05_share_vision_v2":
        raise ValueError("The v2 entrypoint requires a pi05_share_vision_v2 checkpoint")
    sender = config["sender_config"]
    # Support both single-camera and multi-camera configurations
    num_cameras = sender.get("visual_compression_num_cameras", 1)
    num_query_tokens = sender.get("num_query_tokens")

    if not isinstance(num_query_tokens, list):
        raise ValueError("num_query_tokens must be a list")

    # Validate num_query_tokens matches num_cameras
    if len(num_query_tokens) != num_cameras:
        raise ValueError(f"num_query_tokens length ({len(num_query_tokens)}) must match num_cameras ({num_cameras})")

    if any(type(n) is not int or n <= 0 for n in num_query_tokens):
        raise ValueError("All num_query_tokens values must be positive integers")

    if sender.get("visual_history_offsets") != [0]:
        raise ValueError("v2 deployment requires history [0]")

    if not sender.get("use_language_branch"):
        raise ValueError("v2 deployment requires language branch")

    if config.get("prefix_latent_camera_mode") not in ("all", "head"):
        raise ValueError("Unsupported prefix_latent_camera_mode")
    if sender["latent_dim"] != config["receiver_config"]["qfae_latent_dim"]:
        raise ValueError("Sender and receiver latent dimensions disagree")
    return root, config


def load_component(checkpoint, prefix):
    """Read only the requested tensors, never optimizer or unrelated heads."""
    root = Path(checkpoint)
    index = root / "model.safetensors.index.json"
    if index.is_file():
        mapping = json.loads(index.read_text())["weight_map"]
        shards = sorted({name for key, name in mapping.items() if key.startswith(prefix)})
    else:
        shards = ["model.safetensors"]
    tensors = {}
    for shard in shards:
        path = (root / shard).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Checkpoint shard must stay inside checkpoint directory")
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key.startswith(prefix):
                    local_key = key[len(prefix):]
                    if local_key in tensors:
                        raise ValueError(f"Duplicate checkpoint parameter: {key}")
                    tensors[local_key] = handle.get_tensor(key)
    if not tensors:
        raise ValueError(f"Checkpoint has no {prefix} weights")
    return tensors


def assign_weights(model, weights):
    """Strict assignment with only genuinely tied parameter omissions restored."""
    groups = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        groups.setdefault(id(parameter), []).append(name)
    weights = dict(weights)
    for names in groups.values():
        supplied = [name for name in names if name in weights]
        if supplied:
            for name in names:
                weights.setdefault(name, weights[supplied[0]])
    model.load_state_dict(weights, strict=True, assign=True)
    if any(t.is_meta for t in list(model.parameters()) + list(model.buffers())):
        raise RuntimeError("Unmaterialized tensors remain after checkpoint load")
    return model.requires_grad_(False).eval()


def load_receiver(checkpoint, config, device="cuda", attn_implementation="eager"):
    from accelerate import init_empty_weights
    from src.models.vla.pi05_qfae.configuration_pi05_qfae import Pi05QfaeConfig
    from src.models.vla.pi05_qfae.modeling_pi05_qfae import Pi05QfaeModel

    values = dict(config["receiver_config"])
    for key in ("paligemma_config", "action_expert_config"):
        values[key] = dict(values[key], attn_implementation=attn_implementation)
    with init_empty_weights():
        model = Pi05QfaeModel(Pi05QfaeConfig(**values))
    model.paligemma_with_expert.paligemma.tie_weights()
    weights = load_component(checkpoint, "receiver.")
    # Strict assignment preserves the learned qfae_proj instead of reseeding it.
    assign_weights(model, weights)
    model.paligemma_with_expert.paligemma.tie_weights()
    return model.to(device)
