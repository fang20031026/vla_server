#!/usr/bin/env python3
"""
测试改进后的训练脚本
"""

import sys
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_model_loading():
    """测试模型加载功能"""
    print("Testing model loading functionality...")
    
    # 测试参数
    test_args = [
        "--model_name_or_path", "rynnec_with_expert",
        "--dataset_name", "rynnec_with_expert", 
        "--output_dir", "test_output",
        "--seed", "42",
        "--per_device_train_batch_size", "1",
        "--learning_rate", "5e-5",
        "--num_train_epochs", "1"
    ]
    
    try:
        from vla.trainer.train import train
        train(test_args)
        print("✅ Model loading test passed!")
    except Exception as e:
        print(f"❌ Model loading test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_model_loading()
