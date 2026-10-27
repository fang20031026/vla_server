#!/usr/bin/env bash
# 验证三路相机 checkpoint 配置
set -euo pipefail

CHECKPOINT_DIR="${1:-/mnt/nfs_share/temp-data/frank_data/ckpt/multibot_v2/load_dumbel_plates_stageB_attention_unfrozen/checkpoint-25000}"

echo "======================================================================"
echo "验证 Checkpoint: $CHECKPOINT_DIR"
echo "======================================================================"

if [[ ! -f "$CHECKPOINT_DIR/config.json" ]]; then
    echo "❌ 配置文件不存在: $CHECKPOINT_DIR/config.json"
    exit 1
fi

echo ""
echo "【基本信息】"
python3 << EOF
import json
import sys

with open("$CHECKPOINT_DIR/config.json") as f:
    config = json.load(f)

sender = config["sender_config"]
receiver = config["receiver_config"]

print(f"  Model Type: {config.get('model_type')}")
print(f"  Prefix Camera Mode: {config.get('prefix_latent_camera_mode')}")

print("\n【Sender 配置】")
print(f"  相机数量: {sender.get('visual_compression_num_cameras')}")
print(f"  相机列表: {sender.get('visual_compression_camera_names')}")
print(f"  每相机 Tokens: {sender.get('num_query_tokens')}")
print(f"  Latent 维度: {sender.get('latent_dim')}")
print(f"  Visual History: {sender.get('visual_history_offsets')}")
print(f"  Language Branch: {sender.get('use_language_branch')}")

print("\n【Receiver 配置】")
print(f"  QFAE Latent 维度: {receiver.get('qfae_latent_dim')}")

num_tokens = sender.get('num_query_tokens', [])
latent_dim = sender.get('latent_dim')
total = sum(num_tokens)

print("\n【计算的 Latent Shape】")
print(f"  总 Tokens: {total} = {' + '.join(map(str, num_tokens))}")
print(f"  Latent 维度: {latent_dim}")
print(f"  最终 Shape: ({total}, {latent_dim})")

num_cameras = sender.get('visual_compression_num_cameras')
print("\n【编码器选择】")
if num_cameras == 1:
    print("  → 将使用: StageBV2Encoder (单相机)")
else:
    print(f"  → 将使用: StageBV2EncoderMultiCam ({num_cameras} 相机)")

# 验证配置合法性
errors = []
if sender.get('latent_dim') != receiver.get('qfae_latent_dim'):
    errors.append("sender latent_dim 与 receiver qfae_latent_dim 不匹配")

if len(num_tokens) != num_cameras:
    errors.append(f"num_query_tokens 长度 ({len(num_tokens)}) 与 num_cameras ({num_cameras}) 不匹配")

if sender.get('visual_history_offsets') != [0]:
    errors.append("visual_history_offsets 必须是 [0]")

if not sender.get('use_language_branch'):
    errors.append("必须启用 language branch")

if errors:
    print("\n❌ 配置错误:")
    for err in errors:
        print(f"  - {err}")
    sys.exit(1)
else:
    print("\n✅ 配置验证通过！")
EOF

echo ""
echo "======================================================================"
echo "下一步："
echo "  1. 启动服务器: bash scripts/infer/infer_stageb_v2.sh"
echo "  2. 运行客户端: python3 example_websocket_client_multicam.py"
echo "======================================================================"
