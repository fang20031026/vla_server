#!/usr/bin/env python3
"""
WebSocket 客户端示例：三路相机推理

展示如何通过 WebSocket 传入三路相机图像（head, left_wrist, right_wrist）进行推理
适用于需要压缩三路相机的 checkpoint
"""

import numpy as np
from src.serving.websocket_policy import WebsocketClientPolicy


def example_three_camera_inference():
    """示例：三路相机推理"""
    print("=" * 60)
    print("示例：三路相机推理（head + left_wrist + right_wrist）")
    print("=" * 60)

    # 创建客户端
    policy = WebsocketClientPolicy(host="localhost", port=8000)

    # 准备观测数据 - 需要三个相机
    obs = {
        "images": {
            "head": np.random.rand(480, 640, 3).astype(np.uint8),
            "left_wrist": np.random.rand(480, 640, 3).astype(np.uint8),
            "right_wrist": np.random.rand(480, 640, 3).astype(np.uint8),
        },
        "state": np.random.randn(31).astype(np.float32),
        "prompt": "pick up the cup",
    }

    # 执行推理
    print("\n执行推理...")
    result = policy.infer(obs)

    print(f"✅ 推理成功！")
    print(f"输出 actions shape: {result['actions'].shape}")
    print(f"前 5 个 action 值: {result['actions'][:5]}")

    policy.close()


def example_with_real_images():
    """示例：使用真实图像文件"""
    print("\n" + "=" * 60)
    print("示例：使用真实图像文件")
    print("=" * 60)

    import cv2

    # 加载真实图像（假设你有这些文件）
    try:
        head_img = cv2.imread("/path/to/head_camera.jpg")
        left_wrist_img = cv2.imread("/path/to/left_wrist_camera.jpg")
        right_wrist_img = cv2.imread("/path/to/right_wrist_camera.jpg")

        if head_img is None or left_wrist_img is None or right_wrist_img is None:
            raise FileNotFoundError("Image files not found")

        # 转换 BGR 到 RGB
        head_img = cv2.cvtColor(head_img, cv2.COLOR_BGR2RGB)
        left_wrist_img = cv2.cvtColor(left_wrist_img, cv2.COLOR_BGR2RGB)
        right_wrist_img = cv2.cvtColor(right_wrist_img, cv2.COLOR_BGR2RGB)

        # 创建客户端并推理
        policy = WebsocketClientPolicy(host="localhost", port=8000)

        obs = {
            "images": {
                "head": head_img,
                "left_wrist": left_wrist_img,
                "right_wrist": right_wrist_img,
            },
            "state": np.random.randn(31).astype(np.float32),
            "prompt": "pick up the cup",
        }

        result = policy.infer(obs)
        print(f"✅ 推理成功！")
        print(f"输出 actions shape: {result['actions'].shape}")

        policy.close()

    except FileNotFoundError:
        print("⚠️  图像文件不存在，跳过此示例")
        print("   请修改路径为实际的图像文件路径")


def example_continuous_inference():
    """示例：连续推理（模拟机器人控制循环）"""
    print("\n" + "=" * 60)
    print("示例：连续推理（模拟机器人控制循环）")
    print("=" * 60)

    policy = WebsocketClientPolicy(host="localhost", port=8000)

    num_steps = 10
    print(f"运行 {num_steps} 步推理...")

    for step in range(num_steps):
        # 模拟从相机获取图像
        obs = {
            "images": {
                "head": np.random.rand(480, 640, 3).astype(np.uint8),
                "left_wrist": np.random.rand(480, 640, 3).astype(np.uint8),
                "right_wrist": np.random.rand(480, 640, 3).astype(np.uint8),
            },
            "state": np.random.randn(31).astype(np.float32),
            "prompt": "pick up the cup",
        }

        result = policy.infer(obs)
        print(f"  Step {step + 1}/{num_steps}: action shape = {result['actions'].shape}")

    print("✅ 连续推理完成！")
    policy.close()


def example_check_latent_shape():
    """示例：检查服务器返回的 qfae_latents 信息"""
    print("\n" + "=" * 60)
    print("示例：检查服务器 metadata")
    print("=" * 60)

    policy = WebsocketClientPolicy(host="localhost", port=8000)

    # 获取服务器 metadata
    metadata = policy.metadata
    print(f"服务器 metadata:")
    print(f"  dataset_name: {metadata.get('dataset_name')}")
    print(f"  model_type: {metadata.get('model_type')}")
    print(f"  qfae_latents_size: {metadata.get('qfae_latents_size')}")

    latent_size = metadata.get('qfae_latents_size')
    if latent_size:
        total_tokens, latent_dim = latent_size
        print(f"\n期望的 qfae_latents shape: ({total_tokens}, {latent_dim})")
        print(f"  如果是三路相机各 32 tokens: 32 + 32 + 32 = 96 tokens")
        print(f"  latent_dim: {latent_dim} (通常是 1152)")

    policy.close()


def main():
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║  三路相机 Stage-B v2 WebSocket 客户端示例" + " " * 16 + "║")
    print("╚" + "=" * 58 + "╝")

    # 运行示例
    example_check_latent_shape()
    example_three_camera_inference()
    example_continuous_inference()
    # example_with_real_images()  # 需要真实图像文件

    print("\n" + "=" * 60)
    print("✅ 所有示例完成！")
    print("=" * 60)

    print("\n使用说明：")
    print("1. 确保推理服务已启动：")
    print("   bash scripts/infer/infer_stageb_v2.sh")
    print("2. 三路相机必须全部提供：head, left_wrist, right_wrist")
    print("3. 每个相机的图像格式：(H, W, 3) uint8 或 float32")
    print("4. 服务器会自动检测 checkpoint 需要的相机数量")
    print("   - 单相机 checkpoint: 只需要 head")
    print("   - 三相机 checkpoint: 需要 head + left_wrist + right_wrist")


if __name__ == "__main__":
    main()
