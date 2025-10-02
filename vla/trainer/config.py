
from dataclasses import asdict, dataclass, field
from typing import Dict, Any, List
import pathlib

@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="pi0")

    def to_config_kwargs(self, drop_none: bool = True) -> Dict[str, Any]:
        d = asdict(self)
        meta_keys = {
            "model_name_or_path"
        }
        for k in list(d.keys()):
            if k in meta_keys:
                d.pop(k)
        if drop_none:
            d = {k: v for k, v in d.items() if v is not None}
        return d
        
@dataclass
class DataArguments:
    robot_datasets: List[Dict[str, Any]] = field(default_factory=list)
    assets_base_dir: pathlib.Path = field(default_factory=pathlib.Path)