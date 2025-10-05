# 1) 在你的脚本顶部导入并准备好类
from transformers import AutoTokenizer, AutoConfig, AutoImageProcessor
from third_parts.rynnec.model.videollama3_encoder import Videollama3ImageProcessor
from transformers.processing_utils import ProcessorMixin


import os
import json
from typing import Any, Dict, Optional, Union, List
from transformers import ProcessorMixin, AutoTokenizer
from pathlib import Path
import numpy as np
import torch


class VlaBaseProcessor(ProcessorMixin):
    """
    Base processor for VLA.
    """

    DEFAULT_IMAGE_SUBDIR = "image_processor"
    DEFAULT_TEXT_TOKENIZER_SUBDIR = "tokenizer_text"
    DEFAULT_ACTION_TOKENIZER_SUBDIR = "tokenizer_action"

    def __init__(
        self,
        image_processor: Optional[Any] = None,
        tokenizer_text: Optional[Any] = None,
        tokenizer_action: Optional[Any] = None,
        **kwargs
    ):
        self.image_processor = image_processor
        self.tokenizer_text = tokenizer_text
        self.tokenizer_action = tokenizer_action
        self._runtime_kwargs = kwargs
    
    def save_pretrained(self, save_directory: Union[str, Path]):
        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)

        # 从类属性获取映射与类型，允许子类覆盖
        auto_map = getattr(self, "AUTO_MAP", {"AutoProcessor": f"{self.__class__.__module__}.{self.__class__.__name__}"})
        model_type = getattr(self, "MODEL_TYPE", getattr(self, "MODEL_TYPE", "vla-baseprocessor"))

        proc_cfg = {
            "auto_map": auto_map,
            "framework": "pt",
            "model_type": model_type,
            "image_processor_subdir": self.DEFAULT_IMAGE_SUBDIR,
            "tokenizer_text_subdir": self.DEFAULT_TEXT_TOKENIZER_SUBDIR if self.tokenizer_text is not None else None,
            "tokenizer_action_subdir": self.DEFAULT_ACTION_TOKENIZER_SUBDIR if self.tokenizer_action is not None else None,
        }

        with open(save_directory / "processor_config.json", "w", encoding="utf-8") as f:
            json.dump(proc_cfg, f, indent=2, ensure_ascii=False)

        cfg_path = save_directory / "config.json"
        if not cfg_path.exists():
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump({"model_type": model_type}, f, indent=2)
        # 2) 保存 image_processor（优先调用其 save_pretrained）
        img_dir = save_directory / self.DEFAULT_IMAGE_SUBDIR
        try:
            if self.image_processor is None:
                # nothing to save
                pass
            elif hasattr(self.image_processor, "save_pretrained"):
                img_dir.mkdir(exist_ok=True)
                # some image processors require base dir, some require subdir
                # we call save_pretrained(img_dir)
                self.image_processor.save_pretrained(str(img_dir))
            elif hasattr(self.image_processor, "to_dict"):
                img_dir.mkdir(exist_ok=True)
                with open(img_dir / "image_processor_config.json", "w", encoding="utf-8") as f:
                    json.dump(self.image_processor.to_dict(), f, indent=2, ensure_ascii=False)
            else:
                # 无法存储，可记录不可保存说明
                with open(save_directory / "image_processor_info.txt", "w", encoding="utf-8") as f:
                    f.write("Injected image_processor is not serializable by default. Please provide save_pretrained or to_dict.")
        except Exception as e:
            # 不阻塞保存其余内容，但记录异常
            with open(save_directory / "image_processor_save_error.txt", "w", encoding="utf-8") as f:
                f.write(str(e))

        # 3) 保存 tokenizers（如果存在）
        if self.tokenizer_text is not None and hasattr(self.tokenizer_text, "save_pretrained"):
            txt_dir = save_directory / self.DEFAULT_TEXT_TOKENIZER_SUBDIR
            txt_dir.mkdir(exist_ok=True)
            self.tokenizer_text.save_pretrained(str(txt_dir))

        if self.tokenizer_action is not None and hasattr(self.tokenizer_action, "save_pretrained"):
            act_dir = save_directory / self.DEFAULT_ACTION_TOKENIZER_SUBDIR
            act_dir.mkdir(exist_ok=True)
            self.tokenizer_action.save_pretrained(str(act_dir))

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: Union[str, Path], *args, **kwargs):
        base = Path(pretrained_model_name_or_path)
        cfg = {}
        proc_cfg_path = base / "processor_config.json"
        if proc_cfg_path.exists():
            with open(proc_cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)

        # 准备 kwargs：优先用户传入
        init_kwargs = {}
        # 恢复 image_processor：优先尝试调用 known HF style from_pretrained
        img_subdir = cfg.get("image_processor_subdir") or cls.DEFAULT_IMAGE_SUBDIR
        img_dir = base / img_subdir
        image_processor = None
        if "image_processor" in kwargs:
            image_processor = kwargs.pop("image_processor")
        else:
            # try HF style
            if img_dir.exists():
                # try typical patterns: some processors have classfrom_pretrained in other modules.
                # 默认我们尝试 to load by using the same pattern as we saved:
                # 1) try to import image_processor class from a well-known module? (Not assumed)
                # 2) try to call a from_pretrained classmethod on a known class if user provided a hint in extra_config
                # We will try AutoTokenizer-style approach for tokenizers but for image_processor we only
                # attempt to call a known from_pretrained method if present in a serialized object.
                # If img_dir contains image_processor_config.json we will load it as dict.
                config_file = img_dir / "image_processor_config.json"
                if config_file.exists():
                    with open(config_file, "r", encoding="utf-8") as f:
                        img_cfg = json.load(f)
                    # caller may pass a factory in kwargs: image_processor_from_config
                    factory = kwargs.pop("image_processor_from_config", None)
                    if callable(factory):
                        image_processor = factory(img_cfg)
                    else:
                        # fallback: store config in image_processor as dict
                        image_processor = img_cfg
                else:
                    # try more generic dynamic import? skip to tokenizers fallback
                    image_processor = None

        init_kwargs["image_processor"] = image_processor

        # tokenizers
        if "tokenizer_text" in kwargs:
            init_kwargs["tokenizer_text"] = kwargs.pop("tokenizer_text")
        else:
            txt_sub = cfg.get("tokenizer_text_subdir")
            if txt_sub:
                try:
                    init_kwargs["tokenizer_text"] = AutoTokenizer.from_pretrained(str(base / txt_sub))
                except Exception:
                    init_kwargs["tokenizer_text"] = None

        if "tokenizer_action" in kwargs:
            init_kwargs["tokenizer_action"] = kwargs.pop("tokenizer_action")
        else:
            act_sub = cfg.get("tokenizer_action_subdir")
            if act_sub:
                try:
                    init_kwargs["tokenizer_action"] = AutoTokenizer.from_pretrained(str(base / act_sub))
                except Exception:
                    init_kwargs["tokenizer_action"] = None

        # 合并其余用户传入的参数（比如 frames_per_clip 等）
        init_kwargs.update(kwargs)

        return cls(**init_kwargs)


class RynnecVlaProcessor(VlaBaseProcessor):
    AUTO_MAP = {"AutoProcessor": "debug.VLAProcessor"}
    MODEL_TYPE = "rynnecvlaprocessor"

# 2) 找到与模型对应的 config 类并注册
#    这里用 VideoLLaMA3-2B-Image 的预训练配置做键（可以换成你模型真正对应的 repo）
cfg = AutoConfig.from_pretrained("DAMO-NLP-SG/VideoLLaMA3-2B-Image", trust_remote_code=True)
config_cls = cfg.__class__   # 取得 Config 类类型

# 将自定义的图像处理器类注册到 AutoImageProcessor 对应 config key 下
AutoImageProcessor.register(config_cls, Videollama3ImageProcessor, exist_ok=True)

# 3) 然后按你原来的流程实例化子组件并构造 Processor
image_processor = Videollama3ImageProcessor.from_pretrained(
    "DAMO-NLP-SG/VL3-SigLIP-NaViT", trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(
    "DAMO-NLP-SG/VideoLLaMA3-2B-Image", use_fast=True, trust_remote_code=True
)

rynnecvlaprocessor = RynnecVlaProcessor(image_processor=image_processor, tokenizer_text=tokenizer)
rynnecvlaprocessor.save_pretrained("/kpfs-regular/xavier/code/processors/rynnecvlaprocessor")
