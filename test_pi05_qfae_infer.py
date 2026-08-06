#!/usr/bin/env python3
"""
测试脚本：pi05_qfae 推理，支持注入外部视角 latent

使用方式：
1. 使用全零 latent 测试：
   python test_pi05_qfae_infer.py --use-zero-latents

2. 从文件加载 latent 测试：
   python test_pi05_qfae_infer.py --latent-file /path/to/latents.npy

3. 生成随机 latent 测试：
   python test_pi05_qfae_infer.py --use-random-latents
"""

import argparse
import numpy as np
import torch
from pathlib import Path

from src.serving.policy import create_trained_policy


def load_or_create_latents(args):
    """加载或创建测试用的 qfae_latents"""
    if args.latent_file is not None:
        # 从文件加载
        print(f"从文件加载 latents: {args.latent_file}")
        latents = np.load(args.latent_file)
        print(f"  加载的 latents shape: {latents.shape}")

    elif args.use_zero_latents:
        # 使用全零 latents（最安全的测试方式）
        print(f"使用全零 latents: shape ({args.num_latents}, {args.latent_dim})")
        latents = np.zeros((args.num_latents, args.latent_dim), dtype=np.float32)

    elif args.use_random_latents:
        # 使用随机 latents（用于测试管线是否正常工作）
        print(f"使用随机 latents: shape ({args.num_latents}, {args.latent_dim})")
        latents = np.random.randn(args.num_latents, args.latent_dim).astype(np.float32)
        # 归一化到合理范围
        latents = latents / np.sqrt(args.latent_dim)

    else:
        raise ValueError("必须指定 --use-zero-latents, --use-random-latents 或 --latent-file")

    # 验证 shape
    assert latents.ndim == 2, f"latents 必须是 2D，但得到 {latents.ndim}D"
    assert latents.shape[1] == args.latent_dim, \
        f"latents 最后一维必须是 {args.latent_dim}，但得到 {latents.shape[1]}"

    return latents


def create_mock_observation(processor, include_latents=True, latents=None):
    """创建模拟观测数据"""
    obs = processor.generate_mock_observation()

    if include_latents and latents is not None:
        obs["qfae_latents"] = latents
        print(f"  已添加 qfae_latents，shape: {latents.shape}")

    return obs


def main():
    parser = argparse.ArgumentParser(description="测试 pi05_qfae 推理")

    # 模型路径
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="/kpfs-intern/frank/robot-learning-framework-aug-siglip-qfae/examples/checkpoints/pi05_qfae_twobot_blind_box_stage_b/twobot_blind_box_pi05_qfae_stage_b/checkpoint-10000",
        help="模型 checkpoint 路径"
    )

    # latents 来源（三选一）
    latent_group = parser.add_mutually_exclusive_group()
    latent_group.add_argument(
        "--use-zero-latents",
        action="store_true",
        help="使用全零 latents（推荐用于首次测试）"
    )
    latent_group.add_argument(
        "--use-random-latents",
        action="store_true",
        help="使用随机 latents（测试管线是否工作）"
    )
    latent_group.add_argument(
        "--latent-file",
        type=str,
        default=None,
        help="从 .npy 文件加载 latents"
    )

    # latents 参数
    parser.add_argument(
        "--num-latents",
        type=int,
        default=48,
        help="latent 数量（默认 48）"
    )
    parser.add_argument(
        "--latent-dim",
        type=int,
        default=1152,
        help="单个 latent 的维度（默认 1152，SigLIP so400m）"
    )

    # 推理参数
    parser.add_argument(
        "--cfg-beta",
        type=float,
        default=1.5,
        help="CFG beta 系数"
    )
    parser.add_argument(
        "--denoise-num-steps",
        type=int,
        default=10,
        help="去噪步数"
    )
    parser.add_argument(
        "--num-iterations",
        type=int,
        default=3,
        help="推理迭代次数"
    )
    parser.add_argument(
        "--test-without-latents",
        action="store_true",
        help="额外测试不带 latents 的推理（消融实验）"
    )

    args = parser.parse_args()

    # 如果没有指定任何 latent 来源，默认使用全零
    if not (args.use_zero_latents or args.use_random_latents or args.latent_file):
        print("未指定 latent 来源，默认使用全零 latents")
        args.use_zero_latents = True

    print("=" * 60)
    print("测试 pi05_qfae 推理")
    print("=" * 60)

    # 1. 加载模型
    print("\n[1/4] 加载模型...")
    print(f"  Checkpoint: {args.checkpoint}")

    policy = create_trained_policy(
        args.checkpoint,
        attn_implementation="eager",
        torch_dtype="bfloat16",
        warm_up_model=False,
        cfg_beta=args.cfg_beta,
        denoise_num_steps=args.denoise_num_steps,
        metadata={"dataset_name": "astribot"},
    )
    print("  ✅ 模型加载成功")

    # 2. 准备 latents
    print("\n[2/4] 准备 qfae_latents...")
    latents = load_or_create_latents(args)
    print(f"  ✅ latents 准备完成，shape: {latents.shape}")

    # 3. 测试推理（带 latents）
    print("\n[3/4] 测试推理（带 qfae_latents）...")
    for i in range(args.num_iterations):
        print(f"\n  迭代 {i+1}/{args.num_iterations}:")
        obs = create_mock_observation(policy._processor, include_latents=True, latents=latents)

        result = policy.infer(obs)
        actions = result["actions"]
        print(f"    推理成功！")
        print(f"    输出 actions shape: {actions.shape}")
        print(f"    actions 前5个值: {actions[:5]}")

    print("\n  ✅ 带 latents 的推理全部成功")

    # 4. 可选：测试不带 latents 的推理（消融实验）
    if args.test_without_latents:
        print("\n[4/4] 测试推理（不带 qfae_latents，消融实验）...")
        for i in range(args.num_iterations):
            print(f"\n  迭代 {i+1}/{args.num_iterations}:")
            obs = create_mock_observation(policy._processor, include_latents=False, latents=None)

            result = policy.infer(obs)
            actions = result["actions"]
            print(f"    推理成功！")
            print(f"    输出 actions shape: {actions.shape}")
            print(f"    actions 前5个值: {actions[:5]}")

        print("\n  ✅ 不带 latents 的推理全部成功")
    else:
        print("\n[4/4] 跳过消融实验（使用 --test-without-latents 启用）")

    print("\n" + "=" * 60)
    print("✅ 所有测试完成！")
    print("=" * 60)

    print("\n使用建议：")
    print("1. 首次测试：使用 --use-zero-latents（当前）")
    print("2. 验证管线：使用 --use-random-latents")
    print("3. 真实推理：使用 --latent-file /path/to/real_latents.npy")
    print("4. 消融实验：添加 --test-without-latents 对比有无 latents 的效果")


if __name__ == "__main__":
    main()
