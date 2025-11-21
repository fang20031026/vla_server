import importlib
import json
import os
from functools import lru_cache

_MODEL_IMPORTS = {
    "pi0": "vla.models.pi0",
    "pi05": "vla.models.pi05",
    "pi0_small": "vla.models.pi0_small",
    "rdt2vq": "vla.models.rdt2vq",
    "rdt2fm": "vla.models.rdt2fm",
    "wall_x": "vla.models.wall_x",
    "dual_system": "vla.models.dual_system",
    "vla_adapter": "vla.models.vla_adapter",
    "pi06value": "vla.models.pi06_value",
    # ...
}

@lru_cache(maxsize=None)
def ensure_model_registered(model_name_or_path: str):
    """
    Ensure the model is registered.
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