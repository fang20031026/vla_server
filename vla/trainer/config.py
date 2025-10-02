
from dataclasses import dataclass, field


@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="pi0")

@dataclass
class DataArguments:
    dataset_name: str = field(default="pi0")
