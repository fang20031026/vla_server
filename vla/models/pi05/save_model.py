from pathlib import Path
import safetensors.torch
from safetensors.torch import load_file
import torch

from vla.models.pi05.configuration_pi05 import Pi05Config
from vla.models.pi05.modeling_pi05 import Pi05Model


src_dir = Path("/perception/xavier/checkpoints/pi05_base_jax")
dst_dir = Path("/perception/xavier/checkpoints/pi05_base_float32")

config = Pi05Config()
model = Pi05Model(config)
model.to(torch.float32)

# import ipdb; ipdb.set_trace()
state_dict = torch.load(src_dir / "pi05_state_dict.pt")
# state_dict = load_file(src_dir / "model.safetensors")


# model.load_state_dict(state_dict, strict=True)
state_dict_result = model.load_state_dict(state_dict, strict=False)
missing_keys = state_dict_result.missing_keys
unexpected_keys = state_dict_result.unexpected_keys

if missing_keys:
    print("Missing keys in the model:", missing_keys)
else:
    print("No missing keys")

if unexpected_keys:
    print("Unexpected keys in the state_dict:", unexpected_keys)
else:
    print("No unexpected keys")

# safetensors.torch.load_model(model, src_dir / "model.safetensors", device="cuda:0")
# 
model.save_pretrained(dst_dir, safe_serialization=True)