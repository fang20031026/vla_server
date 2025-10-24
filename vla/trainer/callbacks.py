import os
import json
import time
import shutil
import logging
from pathlib import Path
from transformers import TrainerCallback, ProgressCallback
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

class LoggingProgressCallback(ProgressCallback):
    def __init__(self, logger=None, max_str_len: int = 100, decimals: int = 4):
        super().__init__(max_str_len=max_str_len)
        self.logger = logger or logging.getLogger("transformers.progress")
        self.decimals = decimals

    def _format_logs(self, logs: dict) -> dict:
        formatted = {}
        for k, v in logs.items():
            if isinstance(v, float):
                if k == "learning_rate":
                    formatted[k] = format(v, f".{self.decimals}e")
                else:
                    formatted[k] = format(v, f".{self.decimals}f")
            else:
                formatted[k] = v
        return formatted

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero and self.training_bar is not None:
            # make a shallow copy of logs so we can mutate the fields copied
            # but avoid doing any value pickling.
            shallow_logs = {}
            for k, v in logs.items():
                if isinstance(v, str) and len(v) > self.max_str_len:
                    shallow_logs[k] = (
                        f"[String too long to display, length: {len(v)} > {self.max_str_len}. "
                        "Consider increasing `max_str_len` if needed.]"
                    )
                else:
                    shallow_logs[k] = v
            _ = shallow_logs.pop("total_flos", None)
            # round numbers so that it looks better in console
            if "epoch" in shallow_logs:
                shallow_logs["epoch"] = round(shallow_logs["epoch"], 2)

            if hasattr(state, 'global_step'):
                shallow_logs["step"] = state.global_step

            self.logger.info(json.dumps(self._format_logs(shallow_logs), ensure_ascii=False))


class ExtraInfoSaveCallback(TrainerCallback):
    """using for saving extra information to checkpoint"""
    
    def __init__(
        self,
        data_args=None,
        processor_args=None,
        ):
        self.data_args = data_args
        self.processor_args = processor_args

    def on_save(self, args, state, control, **kwargs):
        if state.global_step % args.save_steps == 0:
            self._save_extra_data(args, state)
    
    def on_train_end(self, args, state, control, **kwargs):
        self._save_extra_data(args, state)
    
    def _save_extra_data(self, args, state):
        """save extra data to checkpoint"""
        
        checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}"
        output_dir = os.path.join(args.output_dir, checkpoint_folder, 'extra_args')

        os.makedirs(output_dir, exist_ok=True)

        save_data = {
            'data_args': self._serialize_args(self.data_args),
            'processor_args': self._serialize_args(self.processor_args),
        }
        save_path = os.path.join(output_dir, 'config.json')
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, indent=2, ensure_ascii=False)

        logging.info(f"extra data saved in {save_path}")

        # copy assets to checkpoint
        data_args_dict = self._serialize_args(self.data_args)
        if not data_args_dict or 'assets_base_dir' not in data_args_dict:
            logging.warning("assets_base_dir not found, skipping assets copy")
            return
        assets_base_dir = data_args_dict['assets_base_dir']
        if not os.path.exists(assets_base_dir):
            logging.warning(f"assets_base_dir not found: {assets_base_dir}")
            return

        asserts_dir = os.path.join(output_dir, 'assets')
        os.makedirs(asserts_dir, exist_ok=True)

        self._copy_directory_contents(assets_base_dir, asserts_dir)
        logging.info(f"assets copied in {asserts_dir}")

    def _copy_directory_contents(self, src_dir, dst_dir):
        """recursively copy directory contents"""
        try:
            for item in os.listdir(src_dir):
                src_path = os.path.join(src_dir, item)
                dst_path = os.path.join(dst_dir, item)
                
                if os.path.isdir(src_path):
                    # if directory, recursively copy
                    shutil.copytree(src_path, dst_path, dirs_exist_ok=True)
                else:
                    # if file, copy directly
                    shutil.copy2(src_path, dst_path)
        except Exception as e:
            logging.error(f"error copying directory contents: {e}")
    
    def _serialize_args(self, extra_args):
        """serialize extra_args object"""
        if extra_args is None:
            return None
        try:
            # try to convert extra_args to dictionary
            if hasattr(extra_args, '__dict__'):
                return extra_args.__dict__
            elif hasattr(extra_args, 'to_dict'):
                return extra_args.to_dict()
        except Exception as e:
            logging.error(f"error serializing data_args: {e}")
            return {"error": f"Failed to serialize data_args: {str(e)}"}
