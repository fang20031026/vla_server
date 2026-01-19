import importlib
import json
import os
from functools import lru_cache

__all__ = [
    "ensure_model_registered",
]

# Model imports organized by type
_MODEL_IMPORTS = {
    # VA (Vision-Action) models
    "pi0_small": "src.models.va.pi0_small",

    # VLA (Vision-Language-Action) models
    "pi0": "src.models.vla.pi0",
    "pi05": "src.models.vla.pi05",
    "pi0fast": "src.models.vla.pi0fast",
    "rdt2vq": "src.models.vla.rdt2vq",
    "rdt2fm": "src.models.vla.rdt2fm",
    "wall_x": "src.models.vla.wall_x",
    "adapter": "src.models.vla.adapter",
    "rynnecvla": "src.models.vla.rynnecvla",

    # RM (Reward Model) models
    "pi06value": "src.models.rm.pi06_value",
    "qwen3value": "src.models.rm.qwen3_value",
    "qwen3adv": "src.models.rm.qwen3_adv",

    # RL models
    "pi05star": "src.models.rl.pi05star",

    # AT (Action Tokenizer) models
    "rvqvae": "src.models.at.rvqvae",
    # ...
}

@lru_cache(maxsize=None)
def ensure_model_registered(model_name_or_path: str):
    """
    Ensure the model is registered with HuggingFace AutoConfig/AutoModel/AutoProcessor.

    Args:
        model_name_or_path: Model identifier (e.g., "pi0") or path to checkpoint directory
    """
    if model_name_or_path in _MODEL_IMPORTS:
        importlib.import_module(_MODEL_IMPORTS[model_name_or_path])
        return

    if os.path.isdir(model_name_or_path):
        config_path = os.path.join(model_name_or_path, "config.json")
        if os.path.isfile(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                model_type = json.load(f).get("model_type")
            if model_type:
                ensure_model_registered(model_type)
        return

    try:
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=True)
        ensure_model_registered(config.model_type)
    except Exception:
        raise ValueError(f"Model {model_name_or_path} not found")



