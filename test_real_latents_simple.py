#!/usr/bin/env python3
"""
简化版真实数据推理测试

直接从 parquet 加载 state、actions 和 qfae_latents，
使用 mock 图像进行推理测试（重点验证 latents 是否有效）
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path

from src.serving.policy import create_trained_policy


def main():
    parser = argparse.ArgumentParser(description="简化版真实数据推理测试")

    parser.add_argument(
        "--parquet-file",
        type=str,
        default="/kpfs-intern/frank/dataset/twobot_blind_box_mix_latents/20260716_Cognition_Twobot_put_object_in_box_with_plate_S1_300_1_b/data/chunk-000/episode_000002.parquet",
        help="Parquet 文件路径"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="/kpfs-intern/frank/robot-learning-framework-aug-siglip-qfae/examples/checkpoints/pi05_qfae_twobot_blind_box_stage_b/twobot_blind_box_pi05_qfae_stage_b/checkpoint-10000",
        help="模型 checkpoint 路径"
    )
    parser.add_argument(
        "--frame-idx",
        type=int,
        default=0,
        help="要测试的帧索引"
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=3,
        help="连续测试的帧数"
    )
    parser.add_argument(
        "--compare-actions",
        action="store_true",
        help="对比预测 actions 和真实 actions"
    )

    args = parser.parse_args()

    print("=" * 70)
    print("简化版真实数据推理测试（使用真实 qfae_latents）")
    print("=" * 70)

    # 1. 加载 parquet 数据
    print(f"\n[1/3] 加载数据...")
    print(f"  文件: {args.parquet_file}")

    df = pd.read_parquet(args.parquet_file)
    print(f"  总帧数: {len(df)}")
    print(f"  列名: {list(df.columns)}")

    # 检查必要的列
    if 'qfae_latents' not in df.columns:
        print("  ❌ 错误: 数据集中没有 qfae_latents 列")
        return

    # 2. 加载模型
    print(f"\n[2/3] 加载模型...")
    policy = create_trained_policy(
        args.checkpoint,
        attn_implementation="eager",
        torch_dtype="bfloat16",
        warm_up_model=False,
        cfg_beta=1.5,
        denoise_num_steps=10,
        metadata={"dataset_name": "astribot"},
    )
    print("  ✅ 模型加载成功")

    # 3. 推理测试
    print(f"\n[3/3] 推理测试...")
    print(f"  测试帧范围: {args.frame_idx} - {args.frame_idx + args.num_frames - 1}")

    for i in range(args.num_frames):
        frame_idx = args.frame_idx + i
        if frame_idx >= len(df):
            print(f"  跳过帧 {frame_idx}（超出范围）")
            continue

        row = df.iloc[frame_idx]
        print(f"\n  --- 帧 {frame_idx} ---")

        # 提取 state（处理维度不匹配）
        state = np.array(row['cartesian_so3_dict.cartesian_pose_state'], dtype=np.float32)
        print(f"    原始 state shape: {state.shape}")

        # 如果 state 维度不够，padding 到 31 维
        if len(state) < 31:
            padded_state = np.zeros(31, dtype=np.float32)
            padded_state[:len(state)] = state
            state = padded_state
            print(f"    Padding 后 state shape: {state.shape}")

        # 提取 qfae_latents
        latents_flat = np.array(row['qfae_latents'], dtype=np.float32)
        qfae_latents = latents_flat.reshape(48, 1152)
        print(f"    QFAE latents shape: {qfae_latents.shape}")
        print(f"    QFAE latents 统计: mean={qfae_latents.mean():.4f}, std={qfae_latents.std():.4f}")

        # 提取真实 actions
        true_actions = np.array(row['cartesian_so3_dict.cartesian_pose_command'], dtype=np.float32)
        print(f"    真实 actions shape: {true_actions.shape}")

        # 生成 mock 观测（使用 processor 的 mock 方法）
        obs = policy._processor.generate_mock_observation()

        # 替换为真实数据
        obs['state'] = state
        obs['qfae_latents'] = qfae_latents
        obs['prompt'] = 'put object in box'

        # 执行推理
        try:
            result = policy.infer(obs)
            pred_actions = result['actions']

            print(f"    ✅ 推理成功！")
            print(f"    预测 actions shape: {pred_actions.shape}")

            # 对比前几个维度
            if args.compare_actions:
                compare_len = min(len(pred_actions), len(true_actions), 5)
                print(f"\n    对比前 {compare_len} 个维度:")
                print(f"      预测: {pred_actions[:compare_len]}")
                print(f"      真实: {true_actions[:compare_len]}")

                # 计算误差
                mse = np.mean((pred_actions[:len(true_actions)] - true_actions) ** 2)
                mae = np.mean(np.abs(pred_actions[:len(true_actions)] - true_actions))
                print(f"    MSE: {mse:.6f}")
                print(f"    MAE: {mae:.6f}")

        except Exception as e:
            print(f"    ❌ 推理失败: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 70)
    print("✅ 测试完成！")
    print("=" * 70)

    print("\n说明:")
    print("- 使用了真实的 qfae_latents（从数据集加载）")
    print("- 使用了真实的 state（padding 到 31 维）")
    print("- 图像使用 mock 数据（因为视频路径问题）")
    print("- 可以对比预测和真实 actions 来评估效果")


if __name__ == "__main__":
    main()
