import os
import json
import time
import shutil
from pathlib import Path
from transformers import TrainerCallback
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR


class DataArgsSaveCallback(TrainerCallback):
    """自定义回调函数，用于在保存检查点时保存data_args和其他额外信息"""
    
    def __init__(self, data_args=None):
        """
        初始化回调函数
        
        Args:   
            data_args: 数据参数对象
        """
        self.data_args = data_args

    def on_save(self, args, state, control, **kwargs):
        """
        在保存检查点时调用此方法
        
        Args:
            args: 训练参数
            state: 训练状态
            control: 控制对象
            **kwargs: 其他参数
        """
        # 检查是否应该保存（根据save_steps设置）
        if state.global_step % args.save_steps == 0:
            self._save_extra_data(args, state)
    
    def on_train_end(self, args, state, control, **kwargs):
        """
        在训练结束时调用此方法，确保最终保存额外数据
        """
        self._save_extra_data(args, state)
    
    def _save_extra_data(self, args, state):
        """保存额外数据到检查点目录"""
        try:
            # 确定输出目录
            if hasattr(state, 'global_step'):
                checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}"
                output_dir = os.path.join(args.output_dir, checkpoint_folder, 'data_args')
            else:
                output_dir = args.output_dir
            
            # 确保目录存在
            os.makedirs(output_dir, exist_ok=True)
            
            # 准备要保存的数据
            save_data = {
                'data_args': self._serialize_data_args(),
            }
            
            # 保存为JSON文件
            save_path = os.path.join(output_dir, 'config.json')
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, indent=2, ensure_ascii=False)
            
            print(f"✅ 额外数据已保存到: {save_path}")
            
            # 复制assets_base_dir中的所有内容到asserts文件夹
            self._copy_assets_to_checkpoint(args, state, output_dir)
            
        except Exception as e:
            print(f"❌ 保存额外数据时出错: {e}")
    
    def _copy_assets_to_checkpoint(self, args, state, output_dir):
        """复制assets_base_dir中的所有内容到检查点的asserts文件夹"""
        try:
            # 从data_args中获取assets_base_dir路径
            data_args_dict = self._serialize_data_args()
            if not data_args_dict or 'assets_base_dir' not in data_args_dict:
                print("⚠️ 未找到assets_base_dir，跳过assets复制")
                return
            
            assets_base_dir = data_args_dict['assets_base_dir']
            
            # 检查源目录是否存在
            if not os.path.exists(assets_base_dir):
                print(f"⚠️ assets_base_dir不存在: {assets_base_dir}")
                return
            
            # 目标asserts目录
            asserts_dir = os.path.join(output_dir, 'asserts')
            os.makedirs(asserts_dir, exist_ok=True)
            
            # 复制assets_base_dir中的所有内容
            self._copy_directory_contents(assets_base_dir, asserts_dir)
            
            print(f"✅ assets已复制到: {asserts_dir}")
            
        except Exception as e:
            print(f"❌ 复制assets时出错: {e}")
    
    def _copy_directory_contents(self, src_dir, dst_dir):
        """递归复制目录中的所有内容"""
        try:
            for item in os.listdir(src_dir):
                src_path = os.path.join(src_dir, item)
                dst_path = os.path.join(dst_dir, item)
                
                if os.path.isdir(src_path):
                    # 如果是目录，递归复制
                    shutil.copytree(src_path, dst_path, dirs_exist_ok=True)
                    print(f"📁 复制目录: {item}")
                else:
                    # 如果是文件，直接复制
                    shutil.copy2(src_path, dst_path)
                    print(f"📄 复制文件: {item}")
                    
        except Exception as e:
            print(f"❌ 复制目录内容时出错: {e}")
    
    def _serialize_data_args(self):
        """序列化data_args对象"""
        if self.data_args is None:
            return None
        
        try:
            # 尝试将data_args转换为字典
            if hasattr(self.data_args, '__dict__'):
                return self.data_args.__dict__
            elif hasattr(self.data_args, 'to_dict'):
                return self.data_args.to_dict()
            else:
                # 如果无法直接转换，尝试手动提取属性
                data_dict = {}
                for attr in dir(self.data_args):
                    if not attr.startswith('_'):
                        try:
                            value = getattr(self.data_args, attr)
                            if not callable(value):
                                data_dict[attr] = value
                        except:
                            pass
                return data_dict
        except Exception as e:
            print(f"⚠️ 序列化data_args时出错: {e}")
            return {"error": f"Failed to serialize data_args: {str(e)}"}
