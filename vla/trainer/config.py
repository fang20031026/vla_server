
from dataclasses import asdict, dataclass, field
from typing import Dict, Any, List, Optional, Union
import pathlib


@dataclass
class ModelArguments:
    """通用模型参数基类"""
    model_name_or_path: str = field(default="pi0")
    model_specific_args: dict = field(default_factory=dict)
    processor_kwargs: dict = field(default_factory=dict)
    
    def to_config_kwargs(self, drop_none: bool = True) -> Dict[str, Any]:
        d = asdict(self)
        meta_keys = {
            "model_name_or_path",
            "model_specific_args",
        }
        for k in list(d.keys()):
            if k in meta_keys:
                d.pop(k)
        d.update(self.model_specific_args)
        if drop_none:
            d = {k: v for k, v in d.items() if v is not None}
        return d

class RynnecWithExpertArguments(ModelArguments):
    model_size: str = field(default="2B")
    max_action_dim: int = field(default=32)
    max_state_dim: int = field(default=32)
    chunk_size: int = field(default=32)
    project_width: int = field(default=768)
    freeze_vision_encoder: bool = field(default=True)
    train_expert_only: bool = field(default=True)
    attention_implementation: str = field(default="eager")
    precision: str = field(default="bfloat16")
    
class RDT2Arguments(ModelArguments):
    use_fm_expert: bool = field(default=False)
    n_obs_steps: int = field(default=1)
    chunk_size: int = field(default=24)
    max_state_dim: int = field(default=20)
    max_action_dim: int = field(default=20)
    selected_layers: List[int] = field(default_factory=lambda: list(range(14)))
    normalizer_path: str = field(default="")

class ModelArgumentsFactory:
    MODEL_CONFIGS = {
        "rynnec_with_expert": RynnecWithExpertArguments,
        "rdt2": RDT2Arguments,
    }
    def create_modelarguments(self, model_name_or_path: str) -> ModelArguments:
        return self.MODEL_CONFIGS[model_name_or_path]

class ProcessorFactory:
    PROCESSOR_CONFIGS = {
        "rynnec_with_expert": RynnecVlaProcessor,
    }
    def create_processorarguments(self, processor_name_or_path: str) -> Any:
        if processor_name_or_path not in self.PROCESSOR_CONFIGS:
            return None
        return self.PROCESSOR_CONFIGS[processor_name_or_path]

@dataclass
class DataArguments:
    robot_datasets: List[Dict[str, Any]] = field(default_factory=list)
    assets_base_dir: pathlib.Path = field(default_factory=pathlib.Path)