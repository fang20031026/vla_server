"""
简单测试多数据集配置功能
"""

def test_data_arguments():
    """测试 DataArguments 的多数据集功能"""
    try:
        from vla.trainer.config import DataArguments
        
        # 创建测试数据
        data_args = DataArguments(
            robot_datasets=[
                {
                    "type": "astribot",
                    "repo_id_list": ["test1", "test2"],
                    "action_range": (0, 31),
                    "skip_frames": 10
                },
                {
                    "type": "astribot",
                    "repo_id_list": ["test3"],
                    "action_range": (0, 31),
                    "skip_frames": 5
                }
            ]
        )
        
        # 测试转换
        configs = data_args.to_data_configs()
        print(f"✓ 成功创建 {len(configs)} 个数据集配置")
        
        # 测试统计功能
        total_repos = data_args.get_total_repo_count()
        dataset_types = data_args.get_dataset_types()
        
        print(f"✓ 总仓库数量: {total_repos}")
        print(f"✓ 数据集类型: {dataset_types}")
        
        return True
        
    except Exception as e:
        print(f"✗ 测试失败: {e}")
        return False

if __name__ == "__main__":
    print("测试多数据集配置功能...")
    success = test_data_arguments()
    if success:
        print("\n🎉 多数据集配置功能正常工作！")
    else:
        print("\n❌ 需要检查实现")
