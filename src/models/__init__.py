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
    "pi05_qfae": "src.models.vla.pi05_qfae",
    "pi05_share_vision": "src.models.vla.pi05_share_vision",
    "lingbotvla": "src.models.vla.lingbotvla",
    "lumo1": "src.models.vla.lumo1",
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


