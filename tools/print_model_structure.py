"""
打印模型结构，用于确定 LoRA target_modules 的正确路径
"""
import sys
sys.path.insert(0, '/kpfs-regular/xavier/code/robot-learning-framework')

from transformers import AutoConfig, AutoModel
from src.models import ensure_model_registered

# 注册模型
ensure_model_registered("pi05")

# 加载配置和模型
config = AutoConfig.from_pretrained("/kpfs-regular/xavier/code/checkpoints/pi05/pi05_base_bfloat16")
model = AutoModel.from_pretrained(
    "/kpfs-regular/xavier/code/checkpoints/pi05/pi05_base_bfloat16",
    config=config,
)

print("=" * 80)
print("Pi05 Model Structure - First 3 Levels")
print("=" * 80)

# 打印前3层模块结构
for name, module in model.named_modules():
    depth = name.count('.')
    if depth <= 2:  # 只打印前3层
        indent = "  " * depth
        module_type = type(module).__name__
        print(f"{indent}{name if name else 'root'} ({module_type})")

print("\n" + "=" * 80)
print("Searching for attention modules (q_proj, k_proj, v_proj, o_proj)")
print("=" * 80)

# 查找注意力相关模块
attn_modules = []
for name, module in model.named_modules():
    if any(x in name for x in ['q_proj', 'k_proj', 'v_proj', 'o_proj']):
        attn_modules.append(name)

# 只打印前5个作为示例
for i, name in enumerate(attn_modules[:5]):
    print(f"{i+1}. {name}")

if len(attn_modules) > 5:
    print(f"... and {len(attn_modules) - 5} more")

print("\n" + "=" * 80)
print("Searching for MLP modules (gate_proj, up_proj, down_proj)")
print("=" * 80)

# 查找 MLP 相关模块
mlp_modules = []
for name, module in model.named_modules():
    if any(x in name for x in ['gate_proj', 'up_proj', 'down_proj']):
        mlp_modules.append(name)

# 只打印前5个作为示例
for i, name in enumerate(mlp_modules[:5]):
    print(f"{i+1}. {name}")

if len(mlp_modules) > 5:
    print(f"... and {len(mlp_modules) - 5} more")

print("\n" + "=" * 80)
print("Searching for gemma_expert modules")
print("=" * 80)

# 查找 gemma_expert 相关模块
expert_modules = []
for name, module in model.named_modules():
    if 'gemma_expert' in name:
        expert_modules.append(name)
        if len(expert_modules) <= 10:  # 只打印前10个
            print(f"{len(expert_modules)}. {name}")

if len(expert_modules) > 10:
    print(f"... and {len(expert_modules) - 10} more")

print("\n" + "=" * 80)
print("Action projection layers")
print("=" * 80)

for name, module in model.named_modules():
    if any(x in name for x in ['action_in_proj', 'action_out_proj', 'time_mlp']):
        print(f"- {name}")
