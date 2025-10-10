import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

device = "cuda:7"
processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", use_fast=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "robotics-diffusion-transformer/RDT2-VQ",
    torch_dtype=torch.bfloat16,
    attn_implementation="eager",
    device_map=device,
).eval()

import ipdb; ipdb.set_trace()