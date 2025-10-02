import pathlib
import abc
import tyro
import logging
from typing import Protocol
import etils.epath as epath
from collections.abc import Sequence
from typing_extensions import override
import dataclasses
from termcolor import colored
from vla.datasets.lerobot_dataset import transforms as _transforms
from vla.utils import normalize as _normalize
from vla.utils import download as _download
from vla.training.pretrained import PreTrainedConfig
from vla.datasets.lerobot_dataset import input_transforms as in_trans

def default_dataset_root() -> str:
    """Default location for the dataset cache."""
    return str(_download.get_cache_dir() / "datasets")

@dataclasses.dataclass(frozen=True)
class DataConfig:
    type: str = dataclasses.field(default="astribot")
    # List of dataset subfolders to be loaded and merged
    repo_id_list: list[str] = dataclasses.field(default_factory=list)
    # custom dataset_root like /share_space/data/right_arm_pick_place_lerobot_so3_30hz_250118/lerobot_so3_data_30hz/
    dataset_root: str | None = dataclasses.field(default_factory=default_dataset_root)
    # Contains precomputed normalization stats. If None, normalization will not be performed.
    norm_stats: dict[str, _transforms.NormStats] | None = None
    # Per-dataset train split ratios
    train_ratios: list[float] = dataclasses.field(default_factory=list)
    # Used to adopt the inputs from a dataset specific format to a common format
    # which is expected by the data transforms.
    repack_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Data transforms, typically include robot specific transformations. Will be applied
    # before the data is normalized. See `model.Observation` and `model.Actions` to learn about the
    # normalized data.
    data_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Model specific transforms. Will be applied after the data is normalized.
    model_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantile_norm: bool = False

    # If true, disable remote syncing and only use local files
    local_files_only: bool = False

    # Action configuration
    action_type: str = dataclasses.field(default="delta_so3")
    action_range: tuple[int, int] = dataclasses.field(default=(0, 31))

    # Optional skip frames to reduce redundancy
    skip_frames: int = dataclasses.field(default=0)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


class GroupFactory(Protocol):
    def __call__(self, model_config: PreTrainedConfig) -> _transforms.Group:
        """Create a group."""

@dataclasses.dataclass(frozen=True)
class ModelTransformFactory(GroupFactory):
    """Creates model transforms for standard models."""

    def __call__(self, model_config: PreTrainedConfig) -> _transforms.Group:
        match model_config.type:
            case "pi0" | "pi0-infer":
                return _transforms.Group(
                    inputs=[
                        _transforms.ResizeImages(224, 224),
                        _transforms.ConvertImageToFloat(0, 255, -1, 1),
                        _transforms.ConvertHWCToCHW(),
                        # _transforms.TokenizePrompt(tokenizer=_tokenizer.PaligemmaTokenizer()),
                    ],
                )
            case "rynnec":
                return _transforms.Group(
                    inputs=[
                        _transforms.ResizeImages(90, 160),
                        _transforms.AugmentImages(),
                        _transforms.ConvertImageToFloat(0, 255, 0, 1),
                        _transforms.ConvertHWCToCHW(),
                    ],
                )
            case "rynnec-infer":
                return _transforms.Group(
                    inputs=[
                        # image processing used in inference
                        _transforms.ResizeImages(180, 320),
                        _transforms.ConvertImageToFloat(0, 255, 0, 1),
                        _transforms.ConvertHWCToCHW(),
                    ],
                )
            case "rdt2" | "rdt2-infer":
                return _transforms.Group(
                    inputs=[
                        _transforms.ResizeImages(384, 384),
                        _transforms.RerangeGripper(0.0, 100.0, 0.088, 0.0),
                    ],
                    outputs=[
                        _transforms.RerangeGripper(0.088, 0.0, 0.0, 100.0),
                    ]
                )
            

@dataclasses.dataclass(frozen=True)
class DataConfigFactory(abc.ABC):
    # Base config that will be updated by the factory.
    base_config: tyro.conf.Suppress[DataConfig | None] = None

    @abc.abstractmethod
    def create(self, norm_stats_path: pathlib.Path | None, model_config: PreTrainedConfig) -> DataConfig:
        """Create a data config.

        Args:
            norm_stats_path: Path to a serialized norm_stats.json to load, or None to skip.
            model_config: The policy config influencing transforms.
        """

    def create_base_config(self, norm_stats_path: pathlib.Path) -> DataConfig:
        return dataclasses.replace(
            self.base_config or DataConfig(),
            norm_stats=self._load_norm_stats(norm_stats_path),
        )

    def _load_norm_stats(self, norm_stats_path: pathlib.Path) -> dict[str, _transforms.NormStats] | None:
        try:
            logging.info(f"norm_stats_path: {norm_stats_path}")
            logging.info(f"repo_id_list: {self.repo_id_list}")
            norm_stats = _normalize.deserialize_json(norm_stats_path.read_text())
            return norm_stats
        except FileNotFoundError:
            logging.warning(colored(f"Norm stats not found in {norm_stats_path}, skipping.", "red", attrs=["bold"]))
        return None


@dataclasses.dataclass(frozen=True)
class LerobotAstribotDataconfig(DataConfigFactory):
    type: str = "astribot"
    repo_id_list: list = dataclasses.field(default_factory=list)
    local_files_only: bool = False  # If true, will disable syncing the dataset from the huggingface hub.
    repack_transforms: dict | None = None  # Repack transforms. Default is used if not provided.
    dataset_root: str | None = None # custom dataset_root
    train_ratios: list[float] = dataclasses.field(default_factory=lambda: [1.0])  # list training ratios for each dataset
    data_transforms: tyro.conf.Suppress[_transforms.Group | None] = None
    use_quantile_norm: bool = False

    action_type: str = "delta_so3"
    action_range: tuple[int, int] = (0, 31)
    # Optional mask to control delta repacking for either joint or so3; if None, fall back to defaults
    delta_action_mask: Sequence[int] | None = None

    # Optional skip frames to reduce redundancy
    skip_frames: int = 0

    @override
    def create(self, norm_stats_path: pathlib.Path | None, model: PreTrainedConfig) -> DataConfig:
        if self.action_type not in ["joints", "delta_joints", "so3", "delta_so3"]:
            raise ValueError(f"Invalid action type: {self.action_type}, should be one of [joints, delta_joints, so3, delta_so3]")

        if self.repack_transforms is not None:
            repack_transforms = _transforms.Group(
                inputs=[
                    _transforms.RepackTransform(self.repack_transforms),
                ],
            )
        else:
            repack_transforms = _transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "head": "images_dict.head.rgb",
                                "left wrist": "images_dict.left.rgb",
                                "right wrist": "images_dict.right.rgb",
                            },

                            "state": "joints_dict.joints_position_state",
                            "actions": "joints_dict.joints_position_command",
                            "prompt": "prompt",
                        }
                    )
                ]
        )
        if self.data_transforms is not None:
            print("use custom data_transforms")

        data_transforms = self.data_transforms or _transforms.Group(
            inputs=[in_trans.AstribotS1Inputs(action_dim=model.max_action_dim, action_range=self.action_range)],
            outputs=[in_trans.AstribotS1Outputs(action_range=self.action_range)],
        )

        # Use delta joint actions
        if self.action_type == "delta_joints":
            delta_action_mask = tuple(self.delta_action_mask) if self.delta_action_mask is not None else (7, -1, 24)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )
        # Use delta so3 actions
        elif self.action_type == "delta_so3":
            delta_action_mask = tuple(self.delta_action_mask) if self.delta_action_mask is not None else (9, 9, 1, 9, 1, 5)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions_so3(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions_so3(delta_action_mask)],
            )
        
        model_transforms = ModelTransformFactory()(model)
        
        if self.train_ratios is None or len(self.train_ratios) < len(self.repo_id_list):
            train_ratios = [1.0] * len(self.repo_id_list)
        else:
            train_ratios = self.train_ratios

        return dataclasses.replace(
            self.create_base_config(norm_stats_path),
            # core
            repack_transforms=repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            # dataset IO / selection
            type=self.type,
            repo_id_list=self.repo_id_list,
            dataset_root=self.dataset_root,
            train_ratios=train_ratios,
            local_files_only=self.local_files_only,
            # misc flags
            use_quantile_norm=self.use_quantile_norm,
            # action config
            action_range=self.action_range,
            action_type=self.action_type,
            # misc config
            skip_frames=self.skip_frames,
        )


@dataclasses.dataclass(frozen=True)
class LerobotAgibotDataconfig(DataConfigFactory):
    type: str = "agibot"
    repo_id_list: list = dataclasses.field(default_factory=list)
    local_files_only: bool = False  # If true, will disable syncing the dataset from the huggingface hub.
    repack_transforms: dict | None = None  # Repack transforms. Default is used if not provided.
    dataset_root: str | None = None # custom dataset_root
    train_ratios: list[float] = dataclasses.field(default_factory=lambda: [1.0])  # list training ratios for each dataset
    data_transforms: tyro.conf.Suppress[_transforms.Group | None] = None
    use_quantile_norm: bool = False

    action_type: str = "delta_so3"
    action_range: tuple[int, int] = (0, 31)
    # Optional mask to control delta repacking for either joint or so3; if None, fall back to defaults
    delta_action_mask: Sequence[int] | None = None

    # Optional skip frames to reduce redundancy
    skip_frames: int = 0

    @override
    def create(self, norm_stats_path: pathlib.Path | None, model: PreTrainedConfig) -> DataConfig:
        if self.action_type not in ["joints", "delta_joints", "so3", "delta_so3"]:
            raise ValueError(f"Invalid action type: {self.action_type}, should be one of [joints, delta_joints, so3, delta_so3]")

        if self.repack_transforms is not None:
            repack_transforms = _transforms.Group(
                inputs=[
                    _transforms.RepackTransform(self.repack_transforms),
                ],
            )
        else:
            repack_transforms = _transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "head": "images_dict.head.rgb",
                                "left wrist": "images_dict.left.rgb",
                                "right wrist": "images_dict.right.rgb",
                            },

                            "state": "joints_dict.joints_position_state",
                            "actions": "joints_dict.joints_position_command",
                            "prompt": "prompt",
                        }
                    )
                ]
        )
        if self.data_transforms is not None:
            print("use custom data_transforms")

        data_transforms = self.data_transforms or _transforms.Group(
            inputs=[in_trans.AstribotS1Inputs(action_dim=model.max_action_dim, action_range=self.action_range)],
            outputs=[in_trans.AstribotS1Outputs(action_range=self.action_range)],
        )

        # Use delta joint actions
        if self.action_type == "delta_joints":
            delta_action_mask = tuple(self.delta_action_mask) if self.delta_action_mask is not None else (7, -1, 24)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )
        # Use delta so3 actions
        elif self.action_type == "delta_so3":
            delta_action_mask = tuple(self.delta_action_mask) if self.delta_action_mask is not None else (9, 9, 1, 9, 1, 5)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions_so3(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions_so3(delta_action_mask)],
            )
        
        model_transforms = ModelTransformFactory()(model)
        
        if self.train_ratios is None or len(self.train_ratios) < len(self.repo_id_list):
            train_ratios = [1.0] * len(self.repo_id_list)
        else:
            train_ratios = self.train_ratios

        return dataclasses.replace(
            self.create_base_config(norm_stats_path),
            # core
            repack_transforms=repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            # dataset IO / selection
            type=self.type,
            repo_id_list=self.repo_id_list,
            dataset_root=self.dataset_root,
            train_ratios=train_ratios,
            local_files_only=self.local_files_only,
            # misc flags
            use_quantile_norm=self.use_quantile_norm,
            # action config
            action_range=self.action_range,
            action_type=self.action_type,
            # misc config
            skip_frames=self.skip_frames,
        )


@dataclasses.dataclass(frozen=True)
class LerobotAgibotDataconfig(DataConfigFactory):
    type: str = "agibot"
    repo_id_list: list = dataclasses.field(default_factory=list)
    local_files_only: bool = False  # If true, will disable syncing the dataset from the huggingface hub.
    repack_transforms: dict | None = None  # Repack transforms. Default is used if not provided.
    dataset_root: str | None = None # custom dataset_root
    train_ratios: list[float] = dataclasses.field(default_factory=lambda: [1.0])  # list training ratios for each dataset
    data_transforms: tyro.conf.Suppress[_transforms.Group | None] = None
    use_quantile_norm: bool = False

    action_type: str = "delta_so3"
    action_range: tuple[int, int] = (0, 31)
    # Optional mask to control delta repacking for either joint or so3; if None, fall back to defaults
    delta_action_mask: Sequence[int] | None = None

    # Optional skip frames to reduce redundancy
    skip_frames: int = 0

    @override
    def create(self, norm_stats_path: pathlib.Path | None, model: PreTrainedConfig) -> DataConfig:
        if self.action_type not in ["joints", "delta_joints", "so3", "delta_so3"]:
            raise ValueError(f"Invalid action type: {self.action_type}, should be one of [joints, delta_joints, so3, delta_so3]")

        if self.repack_transforms is not None:
            repack_transforms = _transforms.Group(
                inputs=[
                    _transforms.RepackTransform(self.repack_transforms),
                ],
            )
        else:
            repack_transforms = _transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "head": "images_dict.head.rgb",
                                "left wrist": "images_dict.left.rgb",
                                "right wrist": "images_dict.right.rgb",
                            },

                            "state": "joints_dict.joints_position_state",
                            "actions": "joints_dict.joints_position_command",
                            "prompt": "prompt",
                        }
                    )
                ]
        )
        if self.data_transforms is not None:
            print("use custom data_transforms")

        data_transforms = self.data_transforms or _transforms.Group(
            inputs=[in_trans.AstribotS1Inputs(action_dim=model.max_action_dim, action_range=self.action_range)],
            outputs=[in_trans.AstribotS1Outputs(action_range=self.action_range)],
        )

        # Use delta joint actions
        if self.action_type == "delta_joints":
            delta_action_mask = tuple(self.delta_action_mask) if self.delta_action_mask is not None else (7, -1, 24)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )
        # Use delta so3 actions
        elif self.action_type == "delta_so3":
            delta_action_mask = tuple(self.delta_action_mask) if self.delta_action_mask is not None else (9, 9, 1, 9, 1, 5)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions_so3(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions_so3(delta_action_mask)],
            )
        
        model_transforms = ModelTransformFactory()(model)
        
        if self.train_ratios is None or len(self.train_ratios) < len(self.repo_id_list):
            train_ratios = [1.0] * len(self.repo_id_list)
        else:
            train_ratios = self.train_ratios

        return dataclasses.replace(
            self.create_base_config(norm_stats_path),
            # core
            repack_transforms=repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            # dataset IO / selection
            type=self.type,
            repo_id_list=self.repo_id_list,
            dataset_root=self.dataset_root,
            train_ratios=train_ratios,
            local_files_only=self.local_files_only,
            # misc flags
            use_quantile_norm=self.use_quantile_norm,
            # action config
            action_range=self.action_range,
            action_type=self.action_type,
            # misc config
            skip_frames=self.skip_frames,
        )


@dataclasses.dataclass(frozen=True)
class LerobotARXR5Dataconfig(DataConfigFactory):
    type: str = "arxr5"
    repo_id_list: list = dataclasses.field(default_factory=list)
    local_files_only: bool = False  # If true, will disable syncing the dataset from the huggingface hub.
    repack_transforms: dict | None = None  # Repack transforms. Default is used if not provided.
    dataset_root: str | None = None # custom dataset_root
    train_ratios: list[float] = dataclasses.field(default_factory=lambda: [1.0])  # list training ratios for each dataset
    data_transforms: tyro.conf.Suppress[_transforms.Group | None] = None
    use_quantile_norm: bool = False

    action_type: str = "delta_so3"
    action_range: tuple[int, int] = (0, 31)
    # Optional mask to control delta repacking for either joint or so3; if None, fall back to defaults
    delta_action_mask: Sequence[int] | None = None

    # Optional skip frames to reduce redundancy
    skip_frames: int = 0

    @override
    def create(self, norm_stats_path: pathlib.Path | None, model: PreTrainedConfig) -> DataConfig:
        if self.action_type not in ["joints", "delta_joints", "so3", "delta_so3"]:
            raise ValueError(f"Invalid action type: {self.action_type}, should be one of [joints, delta_joints, so3, delta_so3]")

        if self.repack_transforms is not None:
            repack_transforms = _transforms.Group(
                inputs=[
                    _transforms.RepackTransform(self.repack_transforms),
                ],
            )
        else:
            repack_transforms = _transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "head": "images_dict.head.rgb",
                                "left wrist": "images_dict.left.rgb",
                                "right wrist": "images_dict.right.rgb",
                            },

                            "state": "joints_dict.joints_position_state",
                            "actions": "joints_dict.joints_position_command",
                            "prompt": "prompt",
                        }
                    )
                ]
        )
        if self.data_transforms is not None:
            print("use custom data_transforms")

        data_transforms = self.data_transforms or _transforms.Group(
            inputs=[in_trans.AstribotS1Inputs(action_dim=model.max_action_dim, action_range=self.action_range)],
            outputs=[in_trans.AstribotS1Outputs(action_range=self.action_range)],
        )

        # Use delta joint actions
        if self.action_type == "delta_joints":
            delta_action_mask = tuple(self.delta_action_mask) if self.delta_action_mask is not None else (7, -1, 24)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )
        # Use delta so3 actions
        elif self.action_type == "delta_so3":
            delta_action_mask = tuple(self.delta_action_mask) if self.delta_action_mask is not None else (9, 9, 1, 9, 1, 5)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions_so3(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions_so3(delta_action_mask)],
            )
        
        model_transforms = ModelTransformFactory()(model)
        
        if self.train_ratios is None or len(self.train_ratios) < len(self.repo_id_list):
            train_ratios = [1.0] * len(self.repo_id_list)
        else:
            train_ratios = self.train_ratios

        return dataclasses.replace(
            self.create_base_config(norm_stats_path),
            # core
            repack_transforms=repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            # dataset IO / selection
            type=self.type,
            repo_id_list=self.repo_id_list,
            dataset_root=self.dataset_root,
            train_ratios=train_ratios,
            local_files_only=self.local_files_only,
            # misc flags
            use_quantile_norm=self.use_quantile_norm,
            # action config
            action_range=self.action_range,
            action_type=self.action_type,
            # misc config
            skip_frames=self.skip_frames,
        )import pathlib
import abc
import tyro
import logging
from typing import Protocol
import etils.epath as epath
from collections.abc import Sequence
from typing_extensions import override
import dataclasses
from termcolor import colored
from vla.datasets.lerobot_data import transforms as _transforms
from vla.utils import normalize as _normalize
from vla.utils import download as _download
from vla.training.pretrained import PreTrainedConfig
from vla.datasets.lerobot_data import input_transforms as in_trans

def default_dataset_root() -> str:
    """Default location for the dataset cache."""
    return str(_download.get_cache_dir() / "datasets")

@dataclasses.dataclass(frozen=True)
class DataConfig:
    type: str = dataclasses.field(default="astribot")
    # List of dataset subfolders to be loaded and merged
    repo_id_list: list[str] = dataclasses.field(default_factory=list)
    # custom dataset_root like /share_space/data/right_arm_pick_place_lerobot_so3_30hz_250118/lerobot_so3_data_30hz/
    dataset_root: str | None = dataclasses.field(default_factory=default_dataset_root)
    # Contains precomputed normalization stats. If None, normalization will not be performed.
    norm_stats: dict[str, _transforms.NormStats] | None = None
    # Per-dataset train split ratios
    train_ratios: list[float] = dataclasses.field(default_factory=list)
    # Used to adopt the inputs from a dataset specific format to a common format
    # which is expected by the data transforms.
    repack_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Data transforms, typically include robot specific transformations. Will be applied
    # before the data is normalized. See `model.Observation` and `model.Actions` to learn about the
    # normalized data.
    data_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Model specific transforms. Will be applied after the data is normalized.
    model_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantile_norm: bool = False

    # If true, disable remote syncing and only use local files
    local_files_only: bool = False

    # Action configuration
    action_type: str = dataclasses.field(default="delta_so3")
    action_range: tuple[int, int] = dataclasses.field(default=(0, 31))

    # Optional skip frames to reduce redundancy
    skip_frames: int = dataclasses.field(default=0)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


class GroupFactory(Protocol):
    def __call__(self, model_config: PreTrainedConfig) -> _transforms.Group:
        """Create a group."""

@dataclasses.dataclass(frozen=True)
class ModelTransformFactory(GroupFactory):
    """Creates model transforms for standard models."""

    def __call__(self, model_config: PreTrainedConfig) -> _transforms.Group:
        match model_config.type:
            case "pi0" | "pi0-infer":
                return _transforms.Group(
                    inputs=[
                        _transforms.ResizeImages(224, 224),
                        _transforms.ConvertImageToFloat(0, 255, -1, 1),
                        _transforms.ConvertHWCToCHW(),
                        # _transforms.TokenizePrompt(tokenizer=_tokenizer.PaligemmaTokenizer()),
                    ],
                )
            case "rynnec":
                return _transforms.Group(
                    inputs=[
                        _transforms.ResizeImages(90, 160),
                        _transforms.AugmentImages(),
                        _transforms.ConvertImageToFloat(0, 255, 0, 1),
                        _transforms.ConvertHWCToCHW(),
                    ],
                )
            case "rynnec-infer":
                return _transforms.Group(
                    inputs=[
                        # image processing used in inference
                        _transforms.ResizeImages(180, 320),
                        _transforms.ConvertImageToFloat(0, 255, 0, 1),
                        _transforms.ConvertHWCToCHW(),
                    ],
                )
            case "rdt2" | "rdt2-infer":
                return _transforms.Group(
                    inputs=[
                        _transforms.ResizeImages(384, 384),
                        _transforms.RerangeGripper(0.0, 100.0, 0.088, 0.0),
                    ],
                    outputs=[
                        _transforms.RerangeGripper(0.088, 0.0, 0.0, 100.0),
                    ]
                )
            

@dataclasses.dataclass(frozen=True)
class DataConfigFactory(abc.ABC):
    # Base config that will be updated by the factory.
    base_config: tyro.conf.Suppress[DataConfig | None] = None

    @abc.abstractmethod
    def create(self, norm_stats_path: pathlib.Path | None, model_config: PreTrainedConfig) -> DataConfig:
        """Create a data config.

        Args:
            norm_stats_path: Path to a serialized norm_stats.json to load, or None to skip.
            model_config: The policy config influencing transforms.
        """

    def create_base_config(self, norm_stats_path: pathlib.Path) -> DataConfig:
        return dataclasses.replace(
            self.base_config or DataConfig(),
            norm_stats=self._load_norm_stats(norm_stats_path),
        )

    def _load_norm_stats(self, norm_stats_path: pathlib.Path) -> dict[str, _transforms.NormStats] | None:
        try:
            logging.info(f"norm_stats_path: {norm_stats_path}")
            logging.info(f"repo_id_list: {self.repo_id_list}")
            norm_stats = _normalize.deserialize_json(norm_stats_path.read_text())
            return norm_stats
        except FileNotFoundError:
            logging.warning(colored(f"Norm stats not found in {norm_stats_path}, skipping.", "red", attrs=["bold"]))
        return None


@dataclasses.dataclass(frozen=True)
class LerobotAstribotDataconfig(DataConfigFactory):
    type: str = "astribot"
    repo_id_list: list = dataclasses.field(default_factory=list)
    local_files_only: bool = False  # If true, will disable syncing the dataset from the huggingface hub.
    repack_transforms: dict | None = None  # Repack transforms. Default is used if not provided.
    dataset_root: str | None = None # custom dataset_root
    train_ratios: list[float] = dataclasses.field(default_factory=lambda: [1.0])  # list training ratios for each dataset
    data_transforms: tyro.conf.Suppress[_transforms.Group | None] = None
    use_quantile_norm: bool = False

    action_type: str = "delta_so3"
    action_range: tuple[int, int] = (0, 31)
    # Optional mask to control delta repacking for either joint or so3; if None, fall back to defaults
    delta_action_mask: Sequence[int] | None = None

    # Optional skip frames to reduce redundancy
    skip_frames: int = 0

    @override
    def create(self, norm_stats_path: pathlib.Path | None, model: PreTrainedConfig) -> DataConfig:
        if self.action_type not in ["joints", "delta_joints", "so3", "delta_so3"]:
            raise ValueError(f"Invalid action type: {self.action_type}, should be one of [joints, delta_joints, so3, delta_so3]")

        if self.repack_transforms is not None:
            repack_transforms = _transforms.Group(
                inputs=[
                    _transforms.RepackTransform(self.repack_transforms),
                ],
            )
        else:
            repack_transforms = _transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "head": "images_dict.head.rgb",
                                "left wrist": "images_dict.left.rgb",
                                "right wrist": "images_dict.right.rgb",
                            },

                            "state": "joints_dict.joints_position_state",
                            "actions": "joints_dict.joints_position_command",
                            "prompt": "prompt",
                        }
                    )
                ]
        )
        if self.data_transforms is not None:
            print("use custom data_transforms")

        data_transforms = self.data_transforms or _transforms.Group(
            inputs=[in_trans.AstribotS1Inputs(action_dim=model.max_action_dim, action_range=self.action_range)],
            outputs=[in_trans.AstribotS1Outputs(action_range=self.action_range)],
        )

        # Use delta joint actions
        if self.action_type == "delta_joints":
            delta_action_mask = tuple(self.delta_action_mask) if self.delta_action_mask is not None else (7, -1, 24)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )
        # Use delta so3 actions
        elif self.action_type == "delta_so3":
            delta_action_mask = tuple(self.delta_action_mask) if self.delta_action_mask is not None else (9, 9, 1, 9, 1, 5)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions_so3(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions_so3(delta_action_mask)],
            )
        
        model_transforms = ModelTransformFactory()(model)
        
        if self.train_ratios is None or len(self.train_ratios) < len(self.repo_id_list):
            train_ratios = [1.0] * len(self.repo_id_list)
        else:
            train_ratios = self.train_ratios

        return dataclasses.replace(
            self.create_base_config(norm_stats_path),
            # core
            repack_transforms=repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            # dataset IO / selection
            type=self.type,
            repo_id_list=self.repo_id_list,
            dataset_root=self.dataset_root,
            train_ratios=train_ratios,
            local_files_only=self.local_files_only,
            # misc flags
            use_quantile_norm=self.use_quantile_norm,
            # action config
            action_range=self.action_range,
            action_type=self.action_type,
            # misc config
            skip_frames=self.skip_frames,
        )


@dataclasses.dataclass(frozen=True)
class LerobotAgibotDataconfig(DataConfigFactory):
    type: str = "agibot"
    repo_id_list: list = dataclasses.field(default_factory=list)
    local_files_only: bool = False  # If true, will disable syncing the dataset from the huggingface hub.
    repack_transforms: dict | None = None  # Repack transforms. Default is used if not provided.
    dataset_root: str | None = None # custom dataset_root
    train_ratios: list[float] = dataclasses.field(default_factory=lambda: [1.0])  # list training ratios for each dataset
    data_transforms: tyro.conf.Suppress[_transforms.Group | None] = None
    use_quantile_norm: bool = False

    action_type: str = "delta_so3"
    action_range: tuple[int, int] = (0, 31)
    # Optional mask to control delta repacking for either joint or so3; if None, fall back to defaults
    delta_action_mask: Sequence[int] | None = None

    # Optional skip frames to reduce redundancy
    skip_frames: int = 0

    @override
    def create(self, norm_stats_path: pathlib.Path | None, model: PreTrainedConfig) -> DataConfig:
        if self.action_type not in ["joints", "delta_joints", "so3", "delta_so3"]:
            raise ValueError(f"Invalid action type: {self.action_type}, should be one of [joints, delta_joints, so3, delta_so3]")

        if self.repack_transforms is not None:
            repack_transforms = _transforms.Group(
                inputs=[
                    _transforms.RepackTransform(self.repack_transforms),
                ],
            )
        else:
            repack_transforms = _transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "head": "images_dict.head.rgb",
                                "left wrist": "images_dict.left.rgb",
                                "right wrist": "images_dict.right.rgb",
                            },

                            "state": "joints_dict.joints_position_state",
                            "actions": "joints_dict.joints_position_command",
                            "prompt": "prompt",
                        }
                    )
                ]
        )
        if self.data_transforms is not None:
            print("use custom data_transforms")

        data_transforms = self.data_transforms or _transforms.Group(
            inputs=[in_trans.AstribotS1Inputs(action_dim=model.max_action_dim, action_range=self.action_range)],
            outputs=[in_trans.AstribotS1Outputs(action_range=self.action_range)],
        )

        # Use delta joint actions
        if self.action_type == "delta_joints":
            delta_action_mask = tuple(self.delta_action_mask) if self.delta_action_mask is not None else (7, -1, 24)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )
        # Use delta so3 actions
        elif self.action_type == "delta_so3":
            delta_action_mask = tuple(self.delta_action_mask) if self.delta_action_mask is not None else (9, 9, 1, 9, 1, 5)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions_so3(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions_so3(delta_action_mask)],
            )
        
        model_transforms = ModelTransformFactory()(model)
        
        if self.train_ratios is None or len(self.train_ratios) < len(self.repo_id_list):
            train_ratios = [1.0] * len(self.repo_id_list)
        else:
            train_ratios = self.train_ratios

        return dataclasses.replace(
            self.create_base_config(norm_stats_path),
            # core
            repack_transforms=repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            # dataset IO / selection
            type=self.type,
            repo_id_list=self.repo_id_list,
            dataset_root=self.dataset_root,
            train_ratios=train_ratios,
            local_files_only=self.local_files_only,
            # misc flags
            use_quantile_norm=self.use_quantile_norm,
            # action config
            action_range=self.action_range,
            action_type=self.action_type,
            # misc config
            skip_frames=self.skip_frames,
        )


@dataclasses.dataclass(frozen=True)
class LerobotAgibotDataconfig(DataConfigFactory):
    type: str = "agibot"
    repo_id_list: list = dataclasses.field(default_factory=list)
    local_files_only: bool = False  # If true, will disable syncing the dataset from the huggingface hub.
    repack_transforms: dict | None = None  # Repack transforms. Default is used if not provided.
    dataset_root: str | None = None # custom dataset_root
    train_ratios: list[float] = dataclasses.field(default_factory=lambda: [1.0])  # list training ratios for each dataset
    data_transforms: tyro.conf.Suppress[_transforms.Group | None] = None
    use_quantile_norm: bool = False

    action_type: str = "delta_so3"
    action_range: tuple[int, int] = (0, 31)
    # Optional mask to control delta repacking for either joint or so3; if None, fall back to defaults
    delta_action_mask: Sequence[int] | None = None

    # Optional skip frames to reduce redundancy
    skip_frames: int = 0

    @override
    def create(self, norm_stats_path: pathlib.Path | None, model: PreTrainedConfig) -> DataConfig:
        if self.action_type not in ["joints", "delta_joints", "so3", "delta_so3"]:
            raise ValueError(f"Invalid action type: {self.action_type}, should be one of [joints, delta_joints, so3, delta_so3]")

        if self.repack_transforms is not None:
            repack_transforms = _transforms.Group(
                inputs=[
                    _transforms.RepackTransform(self.repack_transforms),
                ],
            )
        else:
            repack_transforms = _transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "head": "images_dict.head.rgb",
                                "left wrist": "images_dict.left.rgb",
                                "right wrist": "images_dict.right.rgb",
                            },

                            "state": "joints_dict.joints_position_state",
                            "actions": "joints_dict.joints_position_command",
                            "prompt": "prompt",
                        }
                    )
                ]
        )
        if self.data_transforms is not None:
            print("use custom data_transforms")

        data_transforms = self.data_transforms or _transforms.Group(
            inputs=[in_trans.AstribotS1Inputs(action_dim=model.max_action_dim, action_range=self.action_range)],
            outputs=[in_trans.AstribotS1Outputs(action_range=self.action_range)],
        )

        # Use delta joint actions
        if self.action_type == "delta_joints":
            delta_action_mask = tuple(self.delta_action_mask) if self.delta_action_mask is not None else (7, -1, 24)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )
        # Use delta so3 actions
        elif self.action_type == "delta_so3":
            delta_action_mask = tuple(self.delta_action_mask) if self.delta_action_mask is not None else (9, 9, 1, 9, 1, 5)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions_so3(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions_so3(delta_action_mask)],
            )
        
        model_transforms = ModelTransformFactory()(model)
        
        if self.train_ratios is None or len(self.train_ratios) < len(self.repo_id_list):
            train_ratios = [1.0] * len(self.repo_id_list)
        else:
            train_ratios = self.train_ratios

        return dataclasses.replace(
            self.create_base_config(norm_stats_path),
            # core
            repack_transforms=repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            # dataset IO / selection
            type=self.type,
            repo_id_list=self.repo_id_list,
            dataset_root=self.dataset_root,
            train_ratios=train_ratios,
            local_files_only=self.local_files_only,
            # misc flags
            use_quantile_norm=self.use_quantile_norm,
            # action config
            action_range=self.action_range,
            action_type=self.action_type,
            # misc config
            skip_frames=self.skip_frames,
        )


@dataclasses.dataclass(frozen=True)
class LerobotARXR5Dataconfig(DataConfigFactory):
    type: str = "arxr5"
    repo_id_list: list = dataclasses.field(default_factory=list)
    local_files_only: bool = False  # If true, will disable syncing the dataset from the huggingface hub.
    repack_transforms: dict | None = None  # Repack transforms. Default is used if not provided.
    dataset_root: str | None = None # custom dataset_root
    train_ratios: list[float] = dataclasses.field(default_factory=lambda: [1.0])  # list training ratios for each dataset
    data_transforms: tyro.conf.Suppress[_transforms.Group | None] = None
    use_quantile_norm: bool = False

    action_type: str = "delta_so3"
    action_range: tuple[int, int] = (0, 31)
    # Optional mask to control delta repacking for either joint or so3; if None, fall back to defaults
    delta_action_mask: Sequence[int] | None = None

    # Optional skip frames to reduce redundancy
    skip_frames: int = 0

    @override
    def create(self, norm_stats_path: pathlib.Path | None, model: PreTrainedConfig) -> DataConfig:
        if self.action_type not in ["joints", "delta_joints", "so3", "delta_so3"]:
            raise ValueError(f"Invalid action type: {self.action_type}, should be one of [joints, delta_joints, so3, delta_so3]")

        if self.repack_transforms is not None:
            repack_transforms = _transforms.Group(
                inputs=[
                    _transforms.RepackTransform(self.repack_transforms),
                ],
            )
        else:
            repack_transforms = _transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "head": "images_dict.head.rgb",
                                "left wrist": "images_dict.left.rgb",
                                "right wrist": "images_dict.right.rgb",
                            },

                            "state": "joints_dict.joints_position_state",
                            "actions": "joints_dict.joints_position_command",
                            "prompt": "prompt",
                        }
                    )
                ]
        )
        if self.data_transforms is not None:
            print("use custom data_transforms")

        data_transforms = self.data_transforms or _transforms.Group(
            inputs=[in_trans.AstribotS1Inputs(action_dim=model.max_action_dim, action_range=self.action_range)],
            outputs=[in_trans.AstribotS1Outputs(action_range=self.action_range)],
        )

        # Use delta joint actions
        if self.action_type == "delta_joints":
            delta_action_mask = tuple(self.delta_action_mask) if self.delta_action_mask is not None else (7, -1, 24)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )
        # Use delta so3 actions
        elif self.action_type == "delta_so3":
            delta_action_mask = tuple(self.delta_action_mask) if self.delta_action_mask is not None else (9, 9, 1, 9, 1, 5)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions_so3(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions_so3(delta_action_mask)],
            )
        
        model_transforms = ModelTransformFactory()(model)
        
        if self.train_ratios is None or len(self.train_ratios) < len(self.repo_id_list):
            train_ratios = [1.0] * len(self.repo_id_list)
        else:
            train_ratios = self.train_ratios

        return dataclasses.replace(
            self.create_base_config(norm_stats_path),
            # core
            repack_transforms=repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            # dataset IO / selection
            type=self.type,
            repo_id_list=self.repo_id_list,
            dataset_root=self.dataset_root,
            train_ratios=train_ratios,
            local_files_only=self.local_files_only,
            # misc flags
            use_quantile_norm=self.use_quantile_norm,
            # action config
            action_range=self.action_range,
            action_type=self.action_type,
            # misc config
            skip_frames=self.skip_frames,
        )