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
# 在其上直接改造。与原生 pi0.5 的全部差异都用 `# [QFAE]` 标出。
#
# 差异清单：
#   1. @register_processor("pi05_qfae") + 类名          —— 注册名与类名
#   2. __init__ 新增 qfae_latent_dim / qfae_num_latents  —— 两个新字段
#   3. init_config 带上这两个字段                        —— 存盘/重载往返
#   4. qfae_latents_key 属性                            —— 读 key_mapping
#   5. _to_latent_tensor                                —— flat 列 -> (N, D)
#   6. __call__ 末尾发 qfae_latents / qfae_latent_masks
# 其余（图像变换、动作归一化、prompt 拼装、tokenize）与原文件逐行一致。
# ======================================================================

@register_processor("pi05_qfae")  # [QFAE] 原生是 "pi05"
class Pi05QfaeProcessor(ProcessorMixin, BaseProcessor):
    """Pi05-QFAE 的 processor：在原生 pi0.5 之外，额外产出预编码的外部视角 latent。

    latent 存在数据集的单独一列里（用 ``key_mapping.qfae_latents`` 声明），
    每帧一个 flat 的 float 数组。parquet 存不了原生的二维 cell，所以列是拍平的，
    由本 processor reshape 成 ``(num_latents, qfae_latent_dim)``。

    **这个 reshape 是整条管线里唯一真正危险的一步**：``(N, D)`` 和 ``(D, N)``
    在磁盘上是完全相同的字节，所以写反了会产生垃圾 latent，而模型照样能训到
    loss 下降（它只是学会忽略这一路），最后得出"多视角没用"的假结论。
    因此 ``qfae_latent_dim`` 是**必须显式给定并校验**的，不做推断。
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
        # [QFAE] 单个 latent 向量的宽度。必须与模型 config 的 qfae_latent_dim
        # 以及 stage-1 训练时的 QFAE latent_dim 三者一致。
        qfae_latent_dim: int = 1152,
        # [QFAE] 期望的 latent 个数 N。默认 None = 不检查，接受任意 N
        # （模型侧本来就是变长的）。填上具体数字则变成一道额外的断言，
        # 用于"我确信这批数据应该是 16 个 token"的场景。
        qfae_num_latents: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        # [QFAE] 两个新字段。放在最前面赋值，因为下面 build_input_transforms()
        # 之类的调用可能会间接读到它们。
        self.qfae_latent_dim = int(qfae_latent_dim)
        self.qfae_num_latents = int(qfae_num_latents) if qfae_num_latents else None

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
            # [QFAE] 两个新字段必须进 init_config，否则 save_pretrained /
            # from_pretrained 往返一圈后会退回默认值 —— 而 qfae_latent_dim
            # 退回默认值恰好还是 1152，错了也看不出来，所以这一条不能漏。
            "qfae_latent_dim": self.qfae_latent_dim,
            "qfae_num_latents": self.qfae_num_latents,
        }

    # [QFAE] 新增
    @property
    def qfae_latents_key(self) -> Optional[str]:
        """latent 在数据集里的列名，由 yaml 的 key_mapping.qfae_latents 声明。

        返回 None 表示这次训练不带外部视角 —— 此时 __call__ 不会发出
        qfae_latents，模型侧自动退化成原生 pi0.5。
        """
        return self.key_mapping.get("qfae_latents")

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
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs: Any) -> "Pi05QfaeProcessor":
        """Load processor and tokenizer from a directory.

        Args:
            pretrained_model_name_or_path: Path or repository id.
            kwargs: Any initialization overrides, e.g. `phase="eval"`,
                `normalization_base_path="..."`, etc.

        Returns:
            A Pi05QfaeProcessor instance initialized from saved config.
        """
        # Load processor config
        processor_directory = os.path.join(pretrained_model_name_or_path, "processor")
        config_path = os.path.join(processor_directory, "processor_config.json")
        if not os.path.isfile(config_path):
            raise FileNotFoundError(
                f"Pi05QfaeProcessor config file not found at {config_path}. "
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
        """Build the per-sample input transform pipeline."""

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

        return self.compose_transforms(
            [
                image_transform,
                select_pad_transform,
                action_mode_transform,
                normalize_transform,
            ]
        )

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
          """Generate mock observation that matches the pi05_qfae model's input format"""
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
          return obs

    def __call__(self, instances: Sequence[Dict[str, Any]]) -> BatchFeature:
        """Pack a list of raw instances into a BatchFeature for the model."""
        if not instances:
            raise ValueError("Pi05QfaeProcessor.__call__ received an empty instances list.")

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
            torch.stack([instance[f"{key}_mask"] for instance in instances], dim=0)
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

        # [QFAE] ============ 外部视角 latent 的整理 ============
        latents_key = self.qfae_latents_key
        if latents_key is not None:
            present = [
                latents_key in inst and inst[latents_key] is not None
                for inst in instances
            ]
            if any(present):
                tensors = [
                    self._to_latent_tensor(inst[latents_key]) if ok else None
                    for inst, ok in zip(instances, present, strict=True)
                ]

                # batch 内 N 必须一致，否则没法 stack 成一个张量。
                # 跨 run 变长是支持的（模型侧从 tensor 现读 N），
                # 但同一个 batch 里混着 16 和 32 个 token 是数据错误。
                num_latents = next(t.shape[0] for t in tensors if t is not None)
                if any(t is not None and t.shape[0] != num_latents for t in tensors):
                    counts = sorted({t.shape[0] for t in tensors if t is not None})
                    raise ValueError(
                        f"qfae latents have inconsistent token counts within a batch: "
                        f"{counts}. A variable count is supported across runs but must "
                        "be uniform per batch."
                    )

                # 缺失的样本用零向量占位，但**同时**在 mask 里标成 False。
                # 关键在后者：模型侧靠 mask 把这块从注意力和 position_ids 里
                # 完全排除，零向量本身不会被当成有效 key。
                # 只填零不给 mask 是个真实存在的坑 —— BaseProcessor 对缺失
                # 图像列就是这么干的（造纯黑帧 + mask=False），少了 mask 那半
                # 就会静默训练在垃圾输入上。
                zeros = torch.zeros(
                    num_latents, self.qfae_latent_dim, dtype=torch.float32
                )
                processed["qfae_latents"] = torch.stack(
                    [t if t is not None else zeros for t in tensors], dim=0
                )
                processed["qfae_latent_masks"] = torch.tensor(present, dtype=torch.bool)
            # else: 列声明了但这个数据集里没有 —— 什么都不发，
            # 模型侧退化成原生 pi0.5，而不是训练在全零上。
        # [QFAE] ==============================================

        return BatchFeature(data=processed)

    # [QFAE] 新增
    def _to_latent_tensor(self, raw: Any) -> torch.Tensor:
        """把一帧存储的 latent 列规整成 (N, D) 的 float32 张量。

        输入可能来自三种源：numpy 数组（最常见）、torch 张量、
        或 pyarrow 的 list scalar / python list。
        """
        if isinstance(raw, np.ndarray):
            # ascontiguousarray：parquet 读出来可能是非连续视图，
            # from_numpy 对非连续内存会报错。
            tensor = torch.from_numpy(np.ascontiguousarray(raw))
        elif isinstance(raw, torch.Tensor):
            tensor = raw
        else:  # pyarrow list scalar / python list
            tensor = torch.as_tensor(np.asarray(raw))

        # 统一到 float32。磁盘上通常存 fp16 省空间（48×1152 约 102 KB/帧），
        # 这里升到 fp32，后面模型侧再按需降到 bf16。
        tensor = tensor.to(dtype=torch.float32)
        dim = self.qfae_latent_dim

        if tensor.ndim == 1:
            # 最常见的路径：parquet 存不了二维 cell，所以列是拍平的。
            # 用取模检查，而不是直接 reshape(-1, dim) —— 后者在数量不整除时
            # 会报一个很难读的 shape 错误。
            if tensor.numel() % dim != 0:
                raise ValueError(
                    f"qfae latent column has {tensor.numel()} values, which is not a "
                    f"multiple of qfae_latent_dim={dim}. Check how the column was written."
                )
            tensor = tensor.reshape(-1, dim)
        elif tensor.ndim == 2:
            if tensor.shape[1] != dim:
                if tensor.shape[0] == dim:
                    # 这是整条管线里最危险的失败模式：(N,D) 和 (D,N) 在磁盘上
                    # 字节完全相同，转置后模型照跑、loss 照降（它只是学会忽略
                    # 这一路），最后得出"多视角没用"的假结论。
                    # 刻意**不**在这里帮忙转置 —— 那样磁盘布局就永远是歧义的，
                    # 下一个读这份数据的人还得再猜一次。让写入端改。
                    raise ValueError(
                        f"qfae latents look transposed: got {tuple(tensor.shape)}, "
                        f"expected (N, {dim}). Fix the writer rather than transposing "
                        "here, so the on-disk layout stays unambiguous."
                    )
                raise ValueError(
                    f"qfae latents have last dim {tensor.shape[1]}, expected {dim}."
                )
        else:
            raise ValueError(
                f"qfae latents must be 1-D (flat) or 2-D, got {tensor.ndim}-D."
            )

        # 可选的额外断言。默认 qfae_num_latents=None 时跳过 —— 模型侧本来就
        # 支持变长 N，这道检查只服务于"我确信这批数据是 16 个 token"的场景。
        if self.qfae_num_latents is not None and tensor.shape[0] != self.qfae_num_latents:
            raise ValueError(
                f"qfae latents have {tensor.shape[0]} tokens but processor was "
                f"configured for qfae_num_latents={self.qfae_num_latents}."
            )
        return tensor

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
