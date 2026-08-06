#!/usr/bin/env python3
"""
WebSocket 客户端示例：调用 pi05_qfae 推理服务

展示如何通过 WebSocket 传入 qfae_latents 进行推理
"""

import numpy as np
from src.serving.websocket_policy import WebsocketClientPolicy


def example_basic_inference():
    """示例1：基础推理（带 qfae_latents）"""
    print("=" * 60)
    print("示例1：基础推理（带 qfae_latents）")
    print("=" * 60)

    # 创建客户端
    policy = WebsocketClientPolicy(host="localhost", port=8000)

    # 准备观测数据
    # 假设你有 3 个相机：head, left_wrist, right_wrist
    obs = {
        "images": {
            "head": np.random.rand(480, 640, 3).astype(np.uint8),
            "left_wrist": np.random.rand(480, 640, 3).astype(np.uint8),
            "right_wrist": np.random.rand(480, 640, 3).astype(np.uint8),
        },
        "state": np.random.randn(31).astype(np.float32),
        "prompt": "pick up the cup",
    }

    # 准备 qfae_latents（48 个外部视角 latent）
    # 这里使用全零 latent 作为示例
    # 实际使用时，应该从 SigLIP-QFAE 编码器获取
    qfae_latents = np.zeros((48, 1152), dtype=np.float32)

    # 将 latents 添加到观测中
    obs["qfae_latents"] = qfae_latents

    # 执行推理
    print("\n执行推理...")
    result = policy.infer(obs)

    print(f"✅ 推理成功！")
    print(f"输出 actions shape: {result['actions'].shape}")
    print(f"前 5 个 action 值: {result['actions'][:5]}")

    policy.close()


def example_load_latents_from_file():
    """示例2：从文件加载真实的 qfae_latents"""
    print("\n" + "=" * 60)
    print("示例2：从文件加载真实的 qfae_latents")
    print("=" * 60)

    # 假设你有预先保存的 latents 文件
    latent_file = "/path/to/your/latents.npy"

    try:
        # 从文件加载 latents
        qfae_latents = np.load(latent_file)
        print(f"✅ 从文件加载 latents: {latent_file}")
        print(f"   Shape: {qfae_latents.shape}")

        # 验证 shape
        assert qfae_latents.ndim == 2, "latents 必须是 2D"
        assert qfae_latents.shape[1] == 1152, f"latents 最后一维必须是 1152，实际是 {qfae_latents.shape[1]}"

        # 创建客户端并推理
        policy = WebsocketClientPolicy(host="localhost", port=8000)

        obs = {
            "images": {
                "head": np.random.rand(480, 640, 3).astype(np.uint8),
                "left_wrist": np.random.rand(480, 640, 3).astype(np.uint8),
                "right_wrist": np.random.rand(480, 640, 3).astype(np.uint8),
            },
            "state": np.random.randn(31).astype(np.float32),
            "prompt": "pick up the cup",
            "qfae_latents": qfae_latents,
        }

        result = policy.infer(obs)
        print(f"✅ 推理成功！")
        print(f"输出 actions shape: {result['actions'].shape}")

        policy.close()

    except FileNotFoundError:
        print(f"⚠️  文件不存在: {latent_file}")
        print("   跳过此示例")


def example_random_latents():
    """示例3：使用随机 latents（测试用）"""
    print("\n" + "=" * 60)
    print("示例3：使用随机 latents（测试管线）")
    print("=" * 60)

    policy = WebsocketClientPolicy(host="localhost", port=8000)

    # 生成随机 latents（归一化到合理范围）
    qfae_latents = np.random.randn(48, 1152).astype(np.float32)
    qfae_latents = qfae_latents / np.sqrt(1152)  # 归一化

    obs = {
        "images": {
            "head": np.random.rand(480, 640, 3).astype(np.uint8),
            "left_wrist": np.random.rand(480, 640, 3).astype(np.uint8),
            "right_wrist": np.random.rand(480, 640, 3).astype(np.uint8),
        },
        "state": np.random.randn(31).astype(np.float32),
        "prompt": "pick up the cup",
        "qfae_latents": qfae_latents,
    }

    result = policy.infer(obs)
    print(f"✅ 推理成功！")
    print(f"输出 actions shape: {result['actions'].shape}")

    policy.close()


def example_ablation_without_latents():
    """示例4：消融实验 - 不传入 latents"""
    print("\n" + "=" * 60)
    print("示例4：消融实验 - 不传入 qfae_latents")
    print("=" * 60)

    policy = WebsocketClientPolicy(host="localhost", port=8000)

    # 不传入 qfae_latents
    obs = {
        "images": {
            "head": np.random.rand(480, 640, 3).astype(np.uint8),
            "left_wrist": np.random.rand(480, 640, 3).astype(np.uint8),
            "right_wrist": np.random.rand(480, 640, 3).astype(np.uint8),
        },
        "state": np.random.randn(31).astype(np.float32),
        "prompt": "pick up the cup",
        # 注意：没有 qfae_latents
    }

    result = policy.infer(obs)
    print(f"✅ 推理成功（不带 latents）！")
    print(f"输出 actions shape: {result['actions'].shape}")
    print("注意：性能可能会下降，因为缺少外部视角信息")

    policy.close()


def main():
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║  Pi05-QFAE WebSocket 客户端示例" + " " * 25 + "║")
    print("╚" + "=" * 58 + "╝")

    # 运行所有示例
    example_basic_inference()
    example_random_latents()
    example_ablation_without_latents()
    # example_load_latents_from_file()  # 需要真实文件

    print("\n" + "=" * 60)
    print("✅ 所有示例完成！")
    print("=" * 60)

    print("\n使用说明：")
    print("1. 确保推理服务已启动：bash scripts/infer/infer_pi05_qfae.sh")
    print("2. qfae_latents 的 shape 必须是 (N, 1152)，其中 N 是 latent 数量")
    print("3. 通常 N=48（48 个外部视角）")
    print("4. 如果不传入 latents，模型仍能推理，但精度会下降")


if __name__ == "__main__":
    main()
