from typing import List, Literal, Optional

from transformers import PretrainedConfig

# ======================================================================
# 本文件是 src/models/vla/pi05/configuration_pi05.py 的独立副本（不继承）。
# 与原生 pi0.5 的全部差异都用 `# [QFAE]` 标出；未标注的部分与原文件逐行一致。
#
# 差异清单：
#   1. GemmaQfaeConfig 类名 + model_type   —— 避免与原生全局注册冲突
#   2. Pi05QfaeConfig 类名 + model_type    —— "pi05_qfae"
#   3. sub_configs 指向本文件的 GemmaQfaeConfig
#   4. Pi05QfaeConfig 新增 5 个 qfae_* 字段
# ======================================================================


# [QFAE] 类名 GemmaConfig -> GemmaQfaeConfig
class GemmaQfaeConfig(PretrainedConfig):
    """Configuration for Pi05 PaliGemma and action expert."""

    # [QFAE] 原生是 "pi05_paligemma"。HF 的 CONFIG_MAPPING 是全局的，
    # 同名注册两次会冲突或互相覆盖，所以必须改名。
    model_type = "pi05_qfae_paligemma"

    def __init__(
        self,
        width: int = 2048,
        depth: int = 18,
        mlp_dim: int = 16_384,
        num_heads: int = 8,
        num_kv_heads: int = 1,
        head_dim: int = 256,
        attn_implementation: str = "eager",
        **kwargs):
        self.width = width
        self.depth = depth
        self.mlp_dim = mlp_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.attn_implementation = attn_implementation
        super().__init__(**kwargs)


# [QFAE] 类名 Pi05Config -> Pi05QfaeConfig
class Pi05QfaeConfig(PretrainedConfig):
    """Configuration for Pi05 model.

    [QFAE] 相比原生 pi0.5，额外吃一路离线预编码的外部视角 latent：一个第三方 /
    其他机器人的视角被 SigLIP-QFAE 离线压缩成 ``N`` 个 ``qfae_latent_dim``
    （1152，即 SigLIP so400m 的宽度）维向量，投影到 PaliGemma 宽度后插进 prefix
    —— 位置在原生相机 patch 之后、语言 token 之前。

    ``N`` **不由 config 固定** —— 用 batch 里实际带的数量，所以同一个
    checkpoint 能接受 8 / 16 / 48 个 latent。

    位置选择的理由：整个 pi0.5 prefix 是单一双向块（``att_masks`` 全为 0，见
    modeling 里的 ``make_att_2d_masks``），所以插在语言 token 之前与插在 prefix
    内任何其他位置**注意力等价**；同时又保住了 AR loss 的尾部切片
    （``prefix_out[:, -labels_len:]``）仍然指向语言 token。
    """

    model_type = "pi05_qfae"  # [QFAE] 原生是 "pi05"
    # [QFAE] 子配置类换成本文件里的 GemmaQfaeConfig
    sub_configs = {"paligemma_config": GemmaQfaeConfig, "action_expert_config": GemmaQfaeConfig}

    def __init__(
        self,
        paligemma_config: dict = {
            "width": 2048,
            "depth": 18,
            "mlp_dim": 16_384,
            "num_heads": 8,
            "num_kv_heads": 1,
            "head_dim": 256,
            "attn_implementation": "eager",
        },
        action_expert_config: dict = {
            "width": 1024,
            "depth": 18,
            "mlp_dim": 4096,
            "num_heads": 8,
            "num_kv_heads": 1,
            "head_dim": 256,
            "attn_implementation": "eager",
        },
        chunk_size: int = 32,
        max_action_dim: int = 32,
        remove_image_padding: Optional[List[int]] = [48, 208],
        knowledge_insulating: bool = False,
        ar_loss_weight: float = 1.0,
        freeze_vision_encoder: bool = False,
        train_expert_only: bool = False,

        # [QFAE] ==================== 以下 5 个字段是新增的 ====================
        # 单个 latent 向量的宽度。必须与 stage-1 训练时的 QFAE ``latent_dim``
        # 一致（1152 == SigLIP so400m 的 hidden size）。
        # 这个值是**必须校验**而不是推断的：parquet 里 latent 存成 flat 列，
        # (N, D) 和 (D, N) 在磁盘上是同样的字节，写反了不会报错。
        qfae_latent_dim: int = 1152,
        # 1152 -> paligemma_width 这个投影怎么来：
        #   "copy_projector"  —— 独立的 Linear，用预训练的 multi_modal_projector
        #       权重初始化，之后独立训练。latent 从第 0 步就落在与原生图像
        #       token 同一子空间、同一尺度上，而原生通路的计算图与 baseline
        #       逐比特一致。
        #   "share_projector" —— 直接复用 multi_modal_projector 本身（零新参数，
        #       但 latent 的梯度会同时改动原生通路）。
        #   "random"          —— 全新随机初始化的 Linear（消融用，验证
        #       copy_projector 的初始化红利到底值多少）。
        qfae_projector_mode: Literal["copy_projector", "share_projector", "random"] = "copy_projector",
        # 训练时按样本整块丢弃 latent 的概率。
        # 通过已有的 pad-mask 通道实现，所以被丢样本的注意力与 baseline pi0.5
        # 逐比特一致（详见 modeling 里 _latent_pad_mask 的说明）。
        # 作用：防止模型过度依赖这一路额外视角；同时 eval 时把它设成 1.0
        # 就免费得到一个消融实验。
        qfae_drop_prob: float = 0.15,
        # 冻结投影层。用途是把"stage-1 的 latent 本身是否已经可用"和
        # "一个可学的投影能不能把它救回来"这两件事分开量。
        freeze_qfae_projector: bool = False,
        # 投影前是否加一层 LayerNorm。默认关闭：QFAE 的 latent 本来就是
        # QueryEncoder 末尾 LayerNorm 的输出。留这个开关是备用的尺度校正手段。
        qfae_pre_norm: bool = False,
        # [QFAE] ==============================================================
        **kwargs):

        self.paligemma_config = self.sub_configs["paligemma_config"](**paligemma_config)
        self.action_expert_config = self.sub_configs["action_expert_config"](**action_expert_config)
        self.chunk_size = chunk_size
        self.max_action_dim = max_action_dim
        self.remove_image_padding = remove_image_padding
        self.knowledge_insulating = knowledge_insulating
        self.ar_loss_weight = ar_loss_weight
        self.freeze_vision_encoder = freeze_vision_encoder
        self.train_expert_only = train_expert_only

        # [QFAE] 新增字段的赋值。必须在 super().__init__() **之前** ——
        # PretrainedConfig 会把某些名字（temperature / top_k / max_length ...）
        # 当成自己的保留字段静默覆盖。这个坑在 stage-1 真实踩过：YAML 里写
        # temperature: 0.15，实际生效的是 1.0，全程无警告。所以这里的字段名
        # 都刻意加了 qfae_ 前缀，避开 HF 的保留名。
        self.qfae_latent_dim = qfae_latent_dim
        self.qfae_projector_mode = qfae_projector_mode
        self.qfae_drop_prob = qfae_drop_prob
        self.freeze_qfae_projector = freeze_qfae_projector
        self.qfae_pre_norm = qfae_pre_norm

        super().__init__(**kwargs)
