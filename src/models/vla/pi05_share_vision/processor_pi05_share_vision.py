import os
import json
import copy
import logging
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
)

import torch
import numpy as np
from pathlib import Path
from transformers import (
    BatchFeature,
    GemmaTokenizer,
    ProcessorMixin
)

from src.trainer.trainer import register_processor
from src.utils.BaseProcessor import BaseProcessor
from src.utils.normalize import save

_STATE_DIGITIZE_BINS = np.linspace(-1.0, 1.0, 257, dtype=np.float32)[:-1]  # 256 bins
_IGNORE_INDEX = -100

# ======================================================================
# 本文件是 src/models/vla/pi05/processor_pi05.py 的独立副本（不继承），
# 在其上直接改造。与原生 pi0.5 的全部差异都用 `# [SV]` 标出。
#
# 差异清单：
#   1. @register_processor("pi05_share_vision") + 类名          —— 注册名与类名
#   2. __init__ 新增 external_camera_key / emit_second_view  —— 两个新字段
#   3. init_config 带上这两个字段                        —— 存盘/重载往返
#   3. init_config 带上这两个字段                        —— 存盘/重载往返
#   4. __call__ 末尾把外部视角追加成 images 的最后一路（对比开启时发两个视图）
# 其余（图像变换、动作归一化、prompt 拼装、tokenize）与原文件逐行一致。
# ======================================================================

@register_processor("pi05_share_vision")  # [SV] 原生是 "pi05"
class Pi05ShareVisionProcessor(ProcessorMixin, BaseProcessor):
    """pi0.5 的 processor，额外产出一路外部视角的图像。

    与离线方案（``pi05_qfae``）的关键区别：那一份从 parquet 读**已经编码好的**
    latent 列，本 processor 发的是**原始图像** —— 编码在模型内完成。所以：
      * 不再有 flat 列 reshape，那个"(N,D) 与 (D,N) 字节相同、写反了不报错"的
        陷阱随之消失；
      * 外部视角可以吃数据增强（离线方案里 latent 在某一次特定增强下就固化了）。

    输出布局：``images`` 列表的最后一路（下标 = 本体相机数）是外部视角。
    开启对比分支时那一路是 ``[view0, view1]`` —— 同一帧过两次不同随机种子的
    增强变换，互为正样本。对比权重为 0 时只发一个视图，省一半编码开销。

    外部视角与本体相机**共用同一套图像变换**（同分辨率、同归一化），因为它们
    最终过的是同一个共享的 SigLIP vision tower。
    """
    attributes: ClassVar[List[str]] = ["tokenizer"]
    tokenizer_class: str = "GemmaTokenizer"

    def __init__(
        self,
        key_mapping: Dict[str, Any],
        image_resolution: Dict[str, Tuple[int, int]],
        image_augmentation: Dict[str, Dict[str, Any]],
        action_valid_dim: Dict[str, Tuple[int, int]],
        action_max_dim: int = 32,
        action_mode: Literal["delta_so3", "delta_joints", "absolute"] = "delta_so3",
        action_delta_mask: Optional[Sequence[int]] = None,
        action_axis: Literal["self", "base", "torso"] = "self",
        state_axis: Literal["base", "torso", "abstorso"] = "base",
        normalization_mode: Literal["mean_std", "quantile", "none"] = "none",
        normalization_per_timestep: bool = False,
        normalization_base_path: Optional[str] = None,
        normalization_stats_share: bool = True,
        max_token_length: int = 200,
        state_augment: Optional[Dict[str, Any]] = None,
        tokenizer: Optional[GemmaTokenizer] = None,
        phase: Literal["train", "eval"] = "train",
        # [SV] 外部视角在数据集里的列名。
        # 之所以单独给一个字段而不是塞进 key_mapping["images"]：塞进去会让它被
        # 当成第 4 路本体相机走原生通路（白占 160 个 token），而且
        # src/trainer/train.py 从 key_mapping["images"] 推导 lerobot 的相机白名单，
        # 混在一起就分不出哪路该走编码器。
        # 为 None 时不发外部视角，模型侧自动退化成原生 pi0.5。
        external_camera_key: Optional[str] = None,
        # [SV] 是否为外部视角额外发一个增强视图（对比 loss 需要）。
        # 应与模型 config 的 contrastive_loss_weight > 0 保持一致 —— 发了但模型
        # 不用只是浪费一次增强，不发而模型要用则会静默退化成单视图（对比 loss
        # 不会被计算）。两处不一致不报错，所以配 yaml 时要一起改。
        emit_second_view: bool = False,
        qfae_num_latents: Optional[int] = None,
        qfae_latent_dim: int = 1152,
        base_displacement_enabled: bool = False,
        base_displacement_stats: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        # [SV] 两个新字段。放在最前面赋值，因为下面 build_input_transforms()
        # 之类的调用可能会间接读到它们。
        self.external_camera_key = external_camera_key
        self.emit_second_view = bool(emit_second_view)
        self.qfae_num_latents = qfae_num_latents
        self.qfae_latent_dim = int(qfae_latent_dim)

        # Base displacement: stats从checkpoint的processor_config.json加载
        self.base_displacement_enabled = bool(base_displacement_enabled)
        self.base_displacement_stats = base_displacement_stats or {}
        if self.base_displacement_enabled:
            if not self.base_displacement_stats:
                raise ValueError(
                    "base_displacement_enabled=True requires base_displacement_stats in processor config"
                )
            # 校验stats格式
            method = self.base_displacement_stats.get("method")
            if method != "mean_std":
                raise ValueError(f"Unsupported base_displacement normalization: {method}")

            unit = self.base_displacement_stats.get("unit")
            if unit != "m":
                raise ValueError(f"base_displacement_stats unit must be 'm', got {unit!r}")

            feature_order = self.base_displacement_stats.get("feature_order")
            expected_order = ["self_dx", "self_dy", "peer_dx", "peer_dy"]
            if feature_order != expected_order:
                raise ValueError(
                    f"base_displacement_stats feature_order mismatch: "
                    f"expected {expected_order}, got {feature_order}"
                )

            mean = self.base_displacement_stats.get("mean")
            std = self.base_displacement_stats.get("std")
            if mean is None or std is None:
                raise ValueError("base_displacement_stats missing 'mean' or 'std'")

            self._base_disp_mean = np.array(mean, dtype=np.float32)
            self._base_disp_std = np.array(std, dtype=np.float32)

            if self._base_disp_mean.shape != (2,) or self._base_disp_std.shape != (2,):
                raise ValueError(
                    f"base_displacement_stats mean/std shape mismatch: "
                    f"mean={self._base_disp_mean.shape} std={self._base_disp_std.shape}, expected (2,)"
                )

            if not np.all(np.isfinite(self._base_disp_mean)) or not np.all(np.isfinite(self._base_disp_std)):
                raise ValueError("base_displacement_stats mean/std contain non-finite values")

            if not np.all(self._base_disp_std > 0):
                raise ValueError(f"base_displacement_stats std must be positive, got {self._base_disp_std}")

            logging.info(
                "[BaseDisplacement] Processor normalization enabled: mean=%s std=%s",
                self._base_disp_mean.tolist(), self._base_disp_std.tolist()
            )

        # Phase flag
        self.phase = phase
        self.key_mapping: Dict[str, Any] = copy.deepcopy(key_mapping)

        # Image configuration
        self.image_resolution: Dict[str, Tuple[int, int]] = copy.deepcopy(image_resolution)
        self.image_augmentation: Dict[str, Dict[str, Any]] = copy.deepcopy(image_augmentation)

        # Action configuration
        self.action_valid_dim: Dict[str, Tuple[int, int]] = copy.deepcopy(action_valid_dim)
        self.action_max_dim = action_max_dim
        self.action_mode = action_mode
        self.action_delta_mask = tuple(action_delta_mask) if action_delta_mask is not None else None
        self.state_axis = state_axis
        self.action_axis = action_axis

        # Normalization configuration
        self.normalization_mode = normalization_mode
        self.normalization_per_timestep = normalization_per_timestep
        self.normalization_base_path = normalization_base_path
        self.normalization_stats_share = normalization_stats_share
        self.normalization_stats = self._load_normalization_stats(
            self.normalization_mode,
            self.normalization_base_path,
        )

        # Text tokenization
        self.max_token_length = max_token_length

        # State augmentation: with probability ``drop_prob`` (train only), drop the
        # discretized-state segment from the prompt so the model learns to fall back
        # on vision when proprioception is missing/noisy at deployment.
        state_augment = state_augment or {}
        self.state_drop_prob = float(state_augment.get("drop_prob", 0.0))

        if tokenizer is None:
            tokenizer = GemmaTokenizer.from_pretrained("google/paligemma-3b-pt-224", local_files_only=True)

        # Build transform pipelines
        self.input_transforms = self.build_input_transforms()
        self.output_transforms = self.build_output_transforms()

        # Initialize ProcessorMixin / BaseProcessor
        super().__init__(tokenizer)

    # ---------- Convenience properties ----------
    @property
    def is_train(self) -> bool:
        """Return True if processor is in training phase."""
        return self.phase == "train"

    @property
    def init_config(self) -> Dict[str, Any]:
        """Return a JSON-serializable snapshot of the processor initialization config."""
        return {
            "key_mapping": self.key_mapping,
            "image_resolution": self.image_resolution,
            "image_augmentation": self.image_augmentation,
            "action_valid_dim": self.action_valid_dim,
            "action_max_dim": self.action_max_dim,
            "action_mode": self.action_mode,
            "action_delta_mask": list(self.action_delta_mask) if self.action_delta_mask is not None else None,
            "state_axis": self.state_axis,
            "action_axis": self.action_axis,
            "normalization_mode": self.normalization_mode,
            "normalization_per_timestep": self.normalization_per_timestep,
            "normalization_base_path": self.normalization_base_path,
            "normalization_stats_share": self.normalization_stats_share,
            "max_token_length": self.max_token_length,
            "state_augment": {"drop_prob": self.state_drop_prob},
            # [SV] 两个新字段必须进 init_config，否则 save_pretrained /
            # from_pretrained 往返一圈后会退回默认值 —— external_camera_key
            # 退回 None 就是"静默不发外部视角"，模型照跑但多视角没生效，
            # 属于最难查的那类失败，所以这一条不能漏。
            "external_camera_key": self.external_camera_key,
            "emit_second_view": self.emit_second_view,
            "qfae_num_latents": self.qfae_num_latents,
            "qfae_latent_dim": self.qfae_latent_dim,
            "base_displacement_enabled": self.base_displacement_enabled,
            "base_displacement_stats": self.base_displacement_stats,
        }

    @property
    def qfae_latents_key(self) -> Optional[str]:
        """外部视角 latents 在 obs 里的列名，由 key_mapping.qfae_latents 声明。

        推理时从 A 侧接收；训练（joint）时为 None，模型自己编码。
        [推理侧补丁] 支持接收外部 latents 以配合 predict_actions 的分支。
        """
        return self.key_mapping.get("qfae_latents")

    def normalize_base_displacement(self, raw_displacement: np.ndarray) -> np.ndarray:
        """将4维原始位移(米)归一化为z-score。

        Args:
            raw_displacement: shape (4,) float32, [self_dx, self_dy, peer_dx, peer_dy], 单位米

        Returns:
            normalized: shape (4,) float32, z-score归一化后
        """
        if not self.base_displacement_enabled:
            raise RuntimeError("base_displacement_enabled=False，不能调用normalize_base_displacement")
        raw = np.asarray(raw_displacement, dtype=np.float32).reshape(-1)
        if raw.shape != (4,):
            raise ValueError(f"raw_displacement shape {raw.shape} != (4,)")
        if not np.all(np.isfinite(raw)):
            raise ValueError(f"raw_displacement包含非有限值: {raw}")

        # 4维输入: [self_dx, self_dy, peer_dx, peer_dy]
        # stats只有2维: mean/std for [dx, dy]，self和peer共享统计
        # 归一化公式: normalized = (raw - mean) / std，对每个维度独立
        self_norm = (raw[:2] - self._base_disp_mean) / self._base_disp_std
        peer_norm = (raw[2:] - self._base_disp_mean) / self._base_disp_std
        return np.concatenate([self_norm, peer_norm]).astype(np.float32)

    def _qfae_latent_shape(self) -> tuple[int, int]:
        num_latents = self.qfae_num_latents
        if num_latents is None:
            num_latents = 48
        return int(num_latents), int(self.qfae_latent_dim)

    @classmethod
    def register_auto(cls) -> None:
        """Register this processor for AutoProcessor."""
        cls.register_for_auto_class("AutoProcessor")

    # ---------- Saving / loading ----------
    def save_pretrained(self, save_directory: str, **kwargs: Any) -> None:
        """Save processor, tokenizer, and normalization assets.

        This will create:
            - processor/processor_config.json
            - processor/normalization_stats.json (if available)
            - tokenizer files under processor/
        """
        save_directory = os.path.join(save_directory, "processor")
        os.makedirs(save_directory, exist_ok=True)

        # Save tokenizer (GemmaTokenizer)
        if getattr(self, "tokenizer", None) is not None:
            self.tokenizer.save_pretrained(save_directory)

        # Prepare processor config
        config: Dict[str, Any] = copy.deepcopy(self.init_config)
        config["processor_class"] = self.__class__.__name__
        config["tokenizer_class"] = self.tokenizer.__class__.__name__ if getattr(self, "tokenizer", None) is not None else None
        # Optional: store internal norm path hint for easier loading
        config["normalization_base_path"] = str(Path(save_directory) / "norm_stats")

        config_path = os.path.join(save_directory, "processor_config.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        logging.info(f"processor config file saved in {save_directory}/processor_config.json")

        # Save normalization stats (nested dict)
        if getattr(self, "normalization_stats", None):
            norms_root = Path(save_directory) / "norm_stats"
            norms_root.mkdir(parents=True, exist_ok=True)
            for group_name, stats_dict in self.normalization_stats.items():
                if not stats_dict:
                    continue
                group_dir = norms_root / group_name
                group_dir.mkdir(parents=True, exist_ok=True)
                save(group_dir, stats_dict, norm_name="norm_stats.json")
            logging.info(f"normalization stats saved in {save_directory}/norm_stats/")

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs: Any) -> "Pi05ShareVisionProcessor":
        """Load processor and tokenizer from a directory.

        Args:
            pretrained_model_name_or_path: Path or repository id.
            kwargs: Any initialization overrides, e.g. `phase="eval"`,
                `normalization_base_path="..."`, etc.

        Returns:
            A Pi05ShareVisionProcessor instance initialized from saved config.
        """
        # Load processor config
        processor_directory = os.path.join(pretrained_model_name_or_path, "processor")
        config_path = os.path.join(processor_directory, "processor_config.json")
        if not os.path.isfile(config_path):
            raise FileNotFoundError(
                f"Pi05ShareVisionProcessor config file not found at {config_path}. "
                "Make sure `save_pretrained` was called for this processor."
            )

        with open(config_path, "r", encoding="utf-8") as f:
            init_config: Dict[str, Any] = json.load(f)

        # Remove meta fields
        init_config.pop("processor_class", None)
        init_config.pop("tokenizer_class", None)

        # Type restoration for tuples and sequences
        if "image_resolution" in init_config and isinstance(init_config["image_resolution"], dict):
            init_config["image_resolution"] = {
                k: tuple(v) for k, v in init_config["image_resolution"].items()
            }

        if "action_valid_dim" in init_config and isinstance(init_config["action_valid_dim"], dict):
            init_config["action_valid_dim"] = {
                k: tuple(v) for k, v in init_config["action_valid_dim"].items()
            }

        if "action_delta_mask" in init_config and init_config["action_delta_mask"] is not None:
            init_config["action_delta_mask"] = tuple(init_config["action_delta_mask"])

        model_config_path = Path(pretrained_model_name_or_path) / "config.json"
        if model_config_path.is_file():
            with open(model_config_path, "r", encoding="utf-8") as f:
                model_config = json.load(f)
            latent_kwargs = model_config.get("latent_encoder_kwargs", {}) or {}
            tokens = latent_kwargs.get("num_query_tokens")
            if tokens is not None and "qfae_num_latents" not in init_config:
                if isinstance(tokens, int):
                    init_config["qfae_num_latents"] = int(tokens)
                else:
                    init_config["qfae_num_latents"] = sum(int(item) for item in tokens)
            if "latent_dim" in latent_kwargs and "qfae_latent_dim" not in init_config:
                init_config["qfae_latent_dim"] = int(latent_kwargs["latent_dim"])

        # Load tokenizer unless explicitly provided
        tokenizer = kwargs.pop("tokenizer", None)
        if tokenizer is None:
            tokenizer = GemmaTokenizer.from_pretrained(processor_directory)

        # Force normalization_base_path to the internal saved location
        norms_root = Path(processor_directory) / "norm_stats"
        if norms_root.exists():
            init_config["normalization_base_path"] = str(norms_root)

        # Allow caller to override any init_config field via kwargs
        allowed_override_keys = {
            "phase",
            "key_mapping",
            "normalization_base_path",
            "max_token_length",
        }
        user_overrides = {k: v for k, v in kwargs.items() if k in allowed_override_keys}
        init_config.update(user_overrides)

        return cls(tokenizer=tokenizer, **init_config)

    # ---------- Transform pipelines ----------
    def build_input_transforms(self) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
        """Build the per-sample input transform pipeline.

        When emit_second_view=True, generates a second augmented view for each
        camera (本体 + 外部) by applying the image transform twice with different
        random seeds. The second view is stored as `{camera_key}_view2`.
        """

        state_key = self.key_mapping["state"]
        actions_key = self.key_mapping.get("actions")

        # Image transform (resize, augmentation, normalization)
        image_transform = self.create_image_transform(
            images_mapping=self.key_mapping["images"],
            image_resolution=self.image_resolution,
            image_augmentation=self.image_augmentation,
            rescale_to_minus_one_one=True,
            phase=self.phase,
        )

        # Select and pad state / actions fields
        input_field_keys = [state_key]
        if self.is_train and actions_key is not None:
            input_field_keys.append(actions_key)

        select_pad_transform = self.create_select_pad_transform(
            field_keys=input_field_keys,
            action_valid_dim=self.action_valid_dim,
            action_max_dim=self.action_max_dim,
        )

        # Apply action-mode transform (delta / absolute / frame conversion)
        action_mode_transform = self.create_action_transform(
            mode="apply",
            state_key=state_key,
            actions_key=actions_key if self.is_train else None,
            action_mode=self.action_mode,
            action_delta_mask=self.action_delta_mask,
            state_axis=self.state_axis,
            action_axis=self.action_axis,
            action_valid_dim=self.action_valid_dim,
        )

        # Normalization
        norm_field_mapping: Dict[str, str] = {"state": state_key}
        if self.is_train and actions_key is not None:
            norm_field_mapping["actions"] = actions_key

        normalize_transform = self.create_normalize_transform(
            field_mapping=norm_field_mapping,
            normalization_stats=self.normalization_stats,
            normalization_stats_share=self.normalization_stats_share,
            mode=self.normalization_mode,
        )

        base_transforms = self.compose_transforms(
            [
                image_transform,
                select_pad_transform,
                action_mode_transform,
                normalize_transform,
            ]
        )

        # Create a transform for external cameras (same augmentation as body cameras)
        # Use a generic transform that applies to any image tensor
        import torchvision.transforms as T

        # Build augmentation pipeline from config
        # External cams come as tensors from LeRobotDataset, so skip ToImage/ToTensor
        aug_list = []

        # Use head camera's resolution and augmentation as template for external cams
        head_resolution = self.image_resolution.get('head', [224, 224])
        target_h, target_w = head_resolution

        # Resize with padding (same as create_image_transform)
        def resize_with_pad(img):
            # Input is already a tensor (C, H, W) in [0, 1] range
            if not isinstance(img, torch.Tensor):
                img = torch.from_numpy(img)
            if img.dtype != torch.float32:
                img = img.float() / 255.0

            _, H, W = img.shape
            scale = min(target_h / H, target_w / W)
            new_h, new_w = int(H * scale), int(W * scale)
            img = T.functional.resize(img, [new_h, new_w], antialias=True)
            pad_h, pad_w = target_h - new_h, target_w - new_w
            padding = [pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2]
            return T.functional.pad(img, padding, fill=0)

        aug_list.append(T.Lambda(resize_with_pad))

        # Add augmentation if training
        if self.is_train and 'head' in self.image_augmentation:
            head_aug = self.image_augmentation['head']
            if 'random_resized_crop' in head_aug:
                cfg = head_aug['random_resized_crop']
                aug_list.append(T.RandomResizedCrop(
                    size=[target_h, target_w],
                    scale=cfg.get('scale', [0.9, 1.0]),
                    ratio=cfg.get('ratio', [1.0, 1.0]),
                    antialias=True,
                ))
            if 'color_jitter' in head_aug:
                cfg = head_aug['color_jitter']
                # Only pass non-None parameters to ColorJitter
                jitter_kwargs = {}
                if 'brightness' in cfg and cfg['brightness'] is not None:
                    jitter_kwargs['brightness'] = cfg['brightness']
                if 'contrast' in cfg and cfg['contrast'] is not None:
                    jitter_kwargs['contrast'] = cfg['contrast']
                if 'saturation' in cfg and cfg['saturation'] is not None:
                    jitter_kwargs['saturation'] = cfg['saturation']
                if 'hue' in cfg and cfg['hue'] is not None:
                    jitter_kwargs['hue'] = cfg['hue']
                if jitter_kwargs:
                    aug_list.append(T.ColorJitter(**jitter_kwargs))

        # Rescale to [-1, 1]
        aug_list.append(T.Lambda(lambda x: x * 2.0 - 1.0))

        external_cam_transform = T.Compose(aug_list)

        # Wrapper to handle base transforms + external cameras + optional second view
        def full_transform(sample: Dict[str, Any]) -> Dict[str, Any]:
            # Apply base transforms (handles B's body cameras + state/actions)
            sample = base_transforms(sample)

            # 变换外部视角。先把**原图**收起来 —— 第二视图必须从原图再走一次
            # 变换，不能拿 view1 的结果去变换第二遍：那样 resize 和
            # `x*2-1` 的 rescale 都会被应用两次（值域变成 x*4-3，跑出 [-1,1]），
            # 得到的不是"另一个增强"而是一张坏图。
            raw_ext = {}
            i = 0
            while f"external_cam_{i}" in sample:
                if sample[f"external_cam_{i}"] is not None:
                    raw_ext[i] = sample[f"external_cam_{i}"]
                    sample[f"external_cam_{i}"] = external_cam_transform(raw_ext[i])
                i += 1

            # [Joint] 只给**外部视角**生成第二视图。
            # B 的本体相机不需要：它们只走原生 pi0.5 通路（forward 里的
            # body_images = images[:idx] -> embed_prefix），从头到尾不进编码器 ——
            # recon 的 target 是 feats_by_view[0]（纯外部视角），contrastive 的
            # 输入是 latents_list（同样只来自外部视角）。给 B 生成 view2 纯属
            # 浪费一次 resize + 增强，而且 _collect_external_view 只找
            # external_cam_*_view2，那份数据生成完就会被丢掉。
            if self.emit_second_view:
                for i, raw in raw_ext.items():
                    # 从**原图**再走一次变换。变换内部带随机性，所以两次调用
                    # 得到两个独立增强，互为正样本。
                    sample[f"external_cam_{i}_view2"] = external_cam_transform(
                        raw.clone() if isinstance(raw, torch.Tensor) else raw
                    )

            return sample

        return full_transform

    def build_output_transforms(self) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
        """Build the output transform pipeline (unnorm → restore delta → remove padding)."""

        # 1) Unnormalize actions
        unnormalize_transform = self.create_unnormalize_transform(
            field_mapping={"actions": "actions"},
            normalization_stats=self.normalization_stats,
            normalization_stats_share=self.normalization_stats_share,
            mode=self.normalization_mode,
        )

        # 2) Restore delta actions to absolute space and reference frame
        restore_transform = self.create_action_transform(
            mode="restore",
            state_key="state",
            actions_key="actions",
            action_mode=self.action_mode,
            action_delta_mask=self.action_delta_mask,
            state_axis=self.state_axis,
            action_axis=self.action_axis,
            action_valid_dim=self.action_valid_dim,
        )

        # 3) Remove padded dimensions from actions
        remove_padding_transform = self.create_remove_padding_transform(
            field_keys=["actions"],
            action_valid_dim=self.action_valid_dim,
        )

        return self.compose_transforms(
            [
                unnormalize_transform,
                restore_transform,
                remove_padding_transform,
            ]
        )

    # ---------- Batch packing ----------
    def generate_mock_observation(self) -> Dict[str, Any]:
          """Generate mock observation that matches the pi05_share_vision model's input format"""
          obs = {}
          image_keys = self.key_mapping.get('images', [])
          for img_key in image_keys:
              if img_key in self.image_resolution:
                  H, W = self.image_resolution[img_key]
                  obs[img_key] = np.zeros((3, H, W), dtype=np.float32)

          state_dim = self.action_max_dim
          if self.action_valid_dim:
              state_dim = max(end for _, end in self.action_valid_dim.values())
          obs['state'] = np.zeros(state_dim, dtype=np.float32)
          obs['prompt'] = "This is a fake prompt"

          # [推理侧补丁] 如果配置了 qfae_latents_key，生成假的 latents 用于 warm-up
          # 避免 warm-up 时触发 encoder 延迟构建（训练依赖不存在）
          if self.qfae_latents_key:
              obs[self.qfae_latents_key] = np.zeros(self._qfae_latent_shape(), dtype=np.float32)

          # Base displacement: 预热时提供原始零位移（经过同一归一化路径）
          if self.base_displacement_enabled:
              obs["base_displacement"] = np.zeros(4, dtype=np.float32)

          return obs

    def __call__(self, instances: Sequence[Dict[str, Any]]) -> BatchFeature:
        """Pack a list of raw instances into a BatchFeature for the model."""
        if not instances:
            raise ValueError("Pi05ShareVisionProcessor.__call__ received an empty instances list.")

        state_key = self.key_mapping["state"]
        actions_key = self.key_mapping.get("actions")
        prompt_key = self.key_mapping["prompt"]
        action_token_key = self.key_mapping.get("action_token")
        # Build reversible mapping for image keys
        images_mapping = dict(self.key_mapping["images"])
        reverse_images_mapping = {v: k for k, v in images_mapping.items()}

        processed: Dict[str, Any] = {}
        # State tensor
        processed["state"] = torch.stack([inst[state_key] for inst in instances], dim=0)
        # Actions tensor only in training phase
        if self.is_train and actions_key is not None:
            processed["actions"] = torch.stack([inst[actions_key] for inst in instances], dim=0)

        # Images and image masks
        processed["images"] = [
            torch.stack([instance[key] for instance in instances], dim=0)
            for key in reverse_images_mapping
            if key in instances[0]
        ]
        processed["image_masks"] = [
            torch.stack([
                instance.get(f"{key}_mask", torch.tensor(True, dtype=torch.bool))
                for instance in instances
            ], dim=0)
            for key in reverse_images_mapping
            if key in instances[0]
        ]

        # Prompt field
        cleaned_texts = [
            inst[prompt_key].strip().replace("_", " ").replace("\n", " ")
            for inst in instances
        ]

        # Generate state strings
        discretized_states = np.digitize(processed["state"], bins=_STATE_DIGITIZE_BINS) - 1
        state_strings = [
            " ".join(map(str, ds)) if ds.size > 0 else ""
            for ds in discretized_states
        ]
        # Combine into full prompts. During training, optionally drop the State
        # segment per-sample (state augmentation) so the model does not overfit
        # to always-present proprioception. Eval/deployment always keeps state.
        drop_state = (
            np.random.random(len(state_strings)) < self.state_drop_prob
            if (self.is_train and self.state_drop_prob > 0.0)
            else np.zeros(len(state_strings), dtype=bool)
        )
        full_prompt = [
            f"Task: {text};\nAction: "
            if drop
            else f"Task: {text}, State: {state};\nAction: "
            for text, state, drop in zip(cleaned_texts, state_strings, drop_state, strict=True)
        ]

        inputs = self.tokenizer(
            full_prompt,
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_token_length,
            padding=False,
            return_tensors=None,
        )

        input_ids_list = [torch.tensor(ids, dtype=torch.long) for ids in inputs["input_ids"]]
        prompt_lengths = [len(ids) for ids in input_ids_list]

        if (
            self.is_train
            and action_token_key is not None
            and action_token_key in instances[0]
        ):
            action_tokens = [inst[action_token_key] for inst in instances]

            # Concatenate: prompt + action_tokens + EOS
            input_ids_list = [
                torch.cat([
                    input_ids_list[i],
                    action_tokens[i],
                    torch.tensor([self.tokenizer.eos_token_id], dtype=torch.long),
                ], dim=0)
                for i in range(len(instances))
            ]

            labels_list = [ids.clone() for ids in input_ids_list]
            for i in range(len(instances)):
                prompt_len = prompt_lengths[i]
                labels_list[i][:prompt_len] = -100

            processed["labels"] = torch.nn.utils.rnn.pad_sequence(
                labels_list,
                batch_first=True,
                padding_value=-100,
            )

        processed["input_ids"] = torch.nn.utils.rnn.pad_sequence(
            input_ids_list,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        )
        processed["attention_mask"] = (processed["input_ids"] != self.tokenizer.pad_token_id).bool()

        # [SV] ============ 外部视角的图像 ============
        # 追加成 images 列表的最后 N 路（N = 外部相机数，默认 3）。
        # 下标从 external_camera_index 开始，与模型 config 的布局对应。
        # _collect_external_view 已支持多相机，返回的是 list of cameras。
        ext = self._collect_external_view(instances)
        if ext is not None:
            cams, mask = ext
            if isinstance(cams[0], list):
                # 双视图：_collect_external_view 给的是**按 view 分组**的
                #   [[cam0_v0, cam1_v0, cam2_v0], [cam0_v1, cam1_v1, cam2_v1]]
                # 但模型侧是**按相机**读的（modeling 里
                # `ext_raw = images[idx : idx+n_ext]`，再对每个元素判断是否为
                # list 来取 view），所以这里必须转置成每路相机一个元素：
                #   [[cam0_v0, cam0_v1], [cam1_v0, cam1_v1], [cam2_v0, cam2_v1]]
                # zip(*cams) 就是这个转置。
                #
                # 不转置会静默退化：平铺后 images[idx:idx+n_ext] 取到的是三路
                # 相机的 view0（都是普通 tensor 不是 list），need_second 判成
                # False，对比 loss 全程不计算且不报错，多出来的 view1 张量也
                # 没人读 —— 白解码一遍。
                for per_cam_views in zip(*cams):
                    processed["images"].append(list(per_cam_views))
                    processed["image_masks"].append(mask)
            else:
                # 单视图：cams 直接是 list of cameras
                for cam in cams:
                    processed["images"].append(cam)
                    processed["image_masks"].append(mask)

        # [推理侧补丁] qfae_latents: 外部传入的 latents（A 侧已编码）
        if self.qfae_latents_key:
            latents_list = []
            for inst in instances:
                if self.qfae_latents_key in inst:
                    lat = inst[self.qfae_latents_key]
                    # 如果是拍平的 1D array (55296,) 需要 reshape
                    if isinstance(lat, np.ndarray):
                        if lat.ndim == 1:
                            lat = lat.reshape(self._qfae_latent_shape())
                        latents_list.append(torch.from_numpy(lat.astype(np.float32)))
                    elif torch.is_tensor(lat):
                        latents_list.append(lat.float())
                    else:
                        latents_list.append(None)
                else:
                    latents_list.append(None)

            if any(x is not None for x in latents_list):
                # 只有至少一个 instance 有 latents 时才添加（避免全 None 的无效批次）
                processed["qfae_latents"] = torch.stack([
                    x if x is not None else torch.zeros(
                        self._qfae_latent_shape(), dtype=torch.float32
                    )  # 缺失时用零占位
                    for x in latents_list
                ])

        return BatchFeature(data=processed)

    # [SV] 新增
    def _collect_external_view(self, instances: Sequence[Dict[str, Any]]):
        """收集外部视角的多个相机，返回 ([cam_list], mask) 或 None。

        每个 cam 的形状取决于是否需要对比分支：
          * emit_second_view=False -> (B, 3, H, W) 单个张量
          * emit_second_view=True  -> [(B,3,H,W), (B,3,H,W)] 两个增强视图

        返回格式：
          * 单视图: ([cam0, cam1, cam2], mask)，每个 cam 是 (B,3,H,W)
          * 双视图: ([[cam0_v0, cam1_v0, cam2_v0], [cam0_v1, cam1_v1, cam2_v1]], mask)

        dataset 的 __getitem__ 已经把 A 的相机重命名成 external_cam_0/1/2，
        这里按顺序收集。缺失的样本用零图占位并在 mask 里标 False。

        legacy 单相机模式：若 external_camera_key 被设置（旧配置），仍然支持，
        但返回的是包含单个元素的 list，和多相机模式统一。
        """
        # 探测模式：优先用多相机（external_cam_0/1/2），若都不存在则退回单相机
        if "external_cam_0" in instances[0]:
            # 多相机模式：按下标 0/1/2 收集
            num_cams = 0
            while f"external_cam_{num_cams}" in instances[0]:
                num_cams += 1
            cam_keys = [f"external_cam_{i}" for i in range(num_cams)]
        elif self.external_camera_key is not None:
            # legacy 单相机模式
            cam_keys = [self.external_camera_key]
        else:
            # 既没有 external_cam_* 又没有 external_camera_key：无外部视角
            return None

        # 逐相机收集。一个样本只要有任一相机就算 valid（mask=True）
        present = [
            any(key in inst and inst[key] is not None for key in cam_keys)
            for inst in instances
        ]
        if not any(present):
            return None

        def stack(k: str):
            """把一个 key 在 batch 里的所有值 stack 成 (B, ...)，缺失的填零。"""
            tensors = [inst.get(k) for inst in instances]
            ref = next((t for t in tensors if t is not None), None)
            if ref is None:
                return None
            zeros = torch.zeros_like(ref)
            return torch.stack([t if t is not None else zeros for t in tensors], dim=0)

        mask = torch.tensor(present, dtype=torch.bool)

        # 第一视图：每个相机一个 (B, 3, H, W)
        cams_view1 = []
        for key in cam_keys:
            cam = stack(key)
            if cam is None:
                # 整个 batch 里这个相机都缺失：跳过这个相机
                continue
            cams_view1.append(cam)

        if not cams_view1:
            return None

        if not self.emit_second_view:
            return cams_view1, mask

        # 对比分支：每个相机要第二视图
        # 第二视图的键名约定：input_transforms 把 external_cam_i 变换两次，
        # 第二次的结果写成 external_cam_i_view2。
        cam_keys_v2 = [f"{k}_view2" for k in cam_keys]
        has_v2 = any(
            any(k2 in inst and inst[k2] is not None for k2 in cam_keys_v2)
            for inst in instances
        )
        if not has_v2:
            logging.getLogger(__name__).warning(
                "emit_second_view=True but no '*_view2' keys found in the batch; "
                "falling back to a single view. The contrastive loss will NOT be computed. "
                "Check that build_input_transforms produces the second augmented view for "
                "external cameras."
            )
            return cams_view1, mask

        cams_view2 = []
        for key2 in cam_keys_v2:
            cam = stack(key2)
            if cam is not None:
                cams_view2.append(cam)

        if len(cams_view2) != len(cams_view1):
            logging.getLogger(__name__).warning(
                "emit_second_view=True but view2 camera count (%d) != view1 count (%d); "
                "falling back to single view. Contrastive loss requires all cameras to have "
                "both views.",
                len(cams_view2), len(cams_view1),
            )
            return cams_view1, mask

        return [cams_view1, cams_view2], mask

    # ---------- Post-processing ----------
    def post_process(
        self,
        actions: torch.Tensor,
        state: np.ndarray | torch.Tensor,
        dataset_name: str,
    ) -> np.ndarray:
        """Restore model outputs to absolute action space and return numpy array."""

        if isinstance(state, np.ndarray):
            state = torch.from_numpy(state)

        output = {
            "actions": actions.cpu(),
            "state": state.float().cpu(),
            "dataset_name": dataset_name,
        }

        # Apply: unnormalize → restore delta → remove padding
        output = self.output_transforms(output)

        return output["actions"].cpu().numpy()
