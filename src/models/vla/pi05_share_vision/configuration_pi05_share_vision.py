from typing import Any, Dict, List, Literal, Optional

from transformers import PretrainedConfig

# ======================================================================
# 本文件是 src/models/vla/pi05/configuration_pi05.py 的独立副本（不继承）。
# 与原生 pi0.5 的全部差异都用 `# [SV]` 标出；未标注的部分与原文件逐行一致。
#
# 差异清单：
#   1. GemmaShareVisionConfig 类名 + model_type —— 避免与原生全局注册冲突
#   2. Pi05ShareVisionConfig 类名 + model_type  —— "pi05_share_vision"
#   3. sub_configs 指向本文件的 GemmaShareVisionConfig
#   4. Pi05ShareVisionConfig 新增 10 个字段（在线编码器 + 训练模式 + 辅助 loss）
#
# 与离线方案（src/models/vla/pi05_qfae/）的关系：那一份 latent 由外部管线预先
# 算好、存进 parquet 单独一列；本文件对应的是**在线**版本 —— 编码器进模型，
# 与 pi0.5 联合训练，因此 latent 不再过磁盘。
# ======================================================================


# [SV] 类名 GemmaConfig -> GemmaShareVisionConfig
class GemmaShareVisionConfig(PretrainedConfig):
    """Configuration for Pi05 PaliGemma and action expert."""

    # [SV] 原生是 "pi05_paligemma"。HF 的 CONFIG_MAPPING 是全局的，
    # 同名注册两次会冲突或互相覆盖，所以必须改名。
    model_type = "pi05_share_vision_paligemma"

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


# [SV] 类名 Pi05Config -> Pi05ShareVisionConfig
class Pi05ShareVisionConfig(PretrainedConfig):
    """Configuration for Pi05 model.

    [SV] 相比原生 pi0.5，额外吃一路外部视角（第三方 / 另一台机器人）：该视角的
    图像过 pi0.5 **自己那个** SigLIP vision tower 抽特征，再由一个可插拔的
    latent 编码器压成 ``M`` 个 token，投影到 PaliGemma 宽度后插进 prefix ——
    位置在原生相机 patch 之后、语言 token 之前。

    **vision tower 是共享的，且永久冻结。** pi0.5 自带一个 SigLIP so400m
    （``paligemma_with_expert.paligemma.model.vision_tower``），编码器不再自建。
    两边本来都是冻结的，所以共享没有语义差别，纯粹省 ~400M 参数的显存。既然
    永久冻结，这里连 freeze 开关都不提供 —— 避免"两处配置对同一份参数持不同
    认知"这类静默错误。

    ``M`` **不由 config 固定** —— 由编码器在运行时决定（从它的输出 shape 现读），
    所以换一个压缩率不同的编码器不需要改这里，也不需要重建 checkpoint。

    位置选择的理由：整个 pi0.5 prefix 是单一双向块（``att_masks`` 全为 0，见
    modeling 里的 ``make_att_2d_masks``），所以插在语言 token 之前与插在 prefix
    内任何其他位置**注意力等价**；同时又保住了 AR loss 的尾部切片
    （``prefix_out[:, -labels_len:]``）仍然指向语言 token。
    """

    model_type = "pi05_share_vision"  # [SV] 原生是 "pi05"
    # [SV] 子配置类换成本文件里的 GemmaShareVisionConfig
    sub_configs = {
        "paligemma_config": GemmaShareVisionConfig,
        "action_expert_config": GemmaShareVisionConfig,
    }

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

        # [SV] ==================== 以下 10 个字段是新增的 ====================
        # ---- 训练模式 ----
        # 取代"冻结开关"这种表达方式。原因：把编码器冻住，本质上就等于离线
        # 预编码 latent —— 真正的区别只在于哪一半接收梯度、哪些 loss 参与。
        # 所以用一个字段直接描述这件事：
        #   "joint"        —— VLA 与编码器都训。loss = fm + ar + recon + contrastive
        #   "encoder_only" —— **VLA 连前向都不跑**（不是跑了不回传），
        #                     loss = recon + contrastive。这是 stage-1 的精确
        #                     复现，且省掉双塔 Gemma 的全部开销，快很多。
        #   "vla_only"     —— 编码器冻结且**整段跳过 decoder 与对比分支**，
        #                     loss = fm + ar。等价于在线版的"预编码 latent"，
        #                     用来与离线方案做对照。
        train_mode: Literal["joint", "encoder_only", "vla_only"] = "joint",

        # ---- 可插拔的 latent 编码器 ----
        # 注册表里的名字（见 encoders/__init__.py 的 register_latent_encoder）。
        # 后续会试多种压缩方案，所以编码器不写死在模型里：换方案只需新增一个
        # encoders/xxx.py 并在这里改个名字，模型主体不动。
        latent_encoder_type: str = "qfae",
        # 透传给编码器构造函数的参数。内容由具体编码器定义，本 config 不解释。
        # 例如 qfae 编码器接受 num_query_tokens / encoder_depth / decoder_depth 等。
        latent_encoder_kwargs: Optional[Dict[str, Any]] = None,
        # stage-A 训练好的编码器权重目录（含 *.safetensors）。
        # vla_only 和 joint 都需要它 —— 两种模式都不从随机初始化训编码器：
        #   vla_only 把它冻住当固定的特征压缩器；
        #   joint 以它为起点继续微调。
        # 为 None 时编码器保持随机初始化（只对 encoder_only 从零训才合理）。
        # 加载由编码器自己的 load_stage1_weights 完成，encoder/decoder 用
        # strict=True（错配必须响），projection_head 容许不匹配（它只服务对比
        # loss、训完即丢，宽度还取决于 stage-A 的融合方式）。
        latent_encoder_checkpoint_path: Optional[str] = None,

        # encoder_only checkpoint 会省略永久冻结且体积很大的共享 SigLIP tower。
        # 这里记录它来自哪个完整 checkpoint，恢复时再严格补回。通常不需要在
        # YAML 手填：Pi05ShareVisionModel.from_pretrained 会从加载来源自动写入。
        frozen_vision_tower_checkpoint_path: Optional[str] = None,

        # ---- 辅助 loss 的权重 ----
        # 总 loss = fm_loss + ar_loss_weight * ar_loss
        #           + recon_loss_weight * recon + contrastive_loss_weight * contrastive
        # 保留自监督 loss 的理由：纯靠策略梯度驱动时，latent 可能塌缩成"对策略
        # 有用但信息量低"的捷径表征。重建 loss 是一道独立约束。
        recon_loss_weight: float = 1.0,
        # 沿用 stage-1 run2 的值。设成 0 时**不建 projection_head、也不发第二个
        # 增强视图**，省一半编码开销（对比分支需要同一帧的两个 view）。
        contrastive_loss_weight: float = 0.3,
        # ⚠️ 绝对不能叫 `temperature` —— 那是 HF PretrainedConfig 的保留字段
        # （generation 采样温度），**构造时**就会被覆盖成 1.0，存盘时又被剥离出
        # config.json，全程无警告。stage-1 真实踩过这个坑：YAML 里写 0.15，
        # 实际生效的是 1.0，导致 run2 的实验报告归因至今存疑。
        # 详见 docs/sessions/2026-08-04-temperature失效与state掩码下线.md
        contrastive_temperature: float = 0.15,

        # ---- 外部视角在 images 列表里的位置 ----
        # pi0.5 原生是 3 路本体相机（head / left_wrist / right_wrist），所以
        # 外部视角从下标 3 开始。
        external_camera_index: int = 3,
        # 外部视角占几路。默认 3 —— 与 stage-A 的三相机（head / left_wrist /
        # right_wrist）以及离线方案 ab_pair_spec 的 camera_mapping 对齐，
        # [32,8,8] 压出 48 个 latent。
        # images 的布局因此是：[本体×external_camera_index] + [外部×这个值]，
        # 即外部视角是 images[idx : idx + external_num_cameras] 这个连续切片。
        external_num_cameras: int = 3,

        # ---- 以下三个沿用离线方案已验证的设计（qfae_ 前缀改成 latent_）----
        # latent_dim -> paligemma_width 这个投影怎么来：
        #   "copy_projector"  —— 独立的 Linear，用预训练的 multi_modal_projector
        #       权重初始化，之后独立训练。latent 从第 0 步就落在与原生图像
        #       token 同一子空间、同一尺度上，而原生通路的计算图与 baseline
        #       逐比特一致。
        #   "share_projector" —— 直接复用 multi_modal_projector 本身（零新参数，
        #       但 latent 的梯度会同时改动原生通路）。
        #   "random"          —— 全新随机初始化的 Linear（消融用，验证
        #       copy_projector 的初始化红利到底值多少）。
        # 注意投影的 in_features 不在这里配 —— 由编码器的 latent_dim 属性提供。
        latent_projector_mode: Literal["copy_projector", "share_projector", "random"] = "copy_projector",
        # 训练时按样本整块丢弃 latent 的概率。
        # 通过已有的 pad-mask 通道实现，所以被丢样本的注意力与 baseline pi0.5
        # 逐比特一致（详见 modeling 里 _latent_pad_mask 的说明）。
        # 作用：防止模型过度依赖这一路额外视角；同时 eval 时把它设成 1.0
        # 就免费得到一个消融实验。
        latent_drop_prob: float = 0.15,
        # 冻结投影层（不影响编码器本身，那个由 train_mode 决定）。
        freeze_latent_projector: bool = False,
        # 投影前是否加一层 LayerNorm。默认关闭：QFAE 编码器的输出本来就是
        # 末尾 LayerNorm 的结果。留这个开关是备用的尺度校正手段 —— 换成别的
        # 编码器后，输出尺度未必还落在同一量级。
        latent_pre_norm: bool = False,

        # Base displacement: 双机协作时的底座位移感知（4个token: self_dx, self_dy, peer_dx, peer_dy）
        base_displacement_enabled: bool = False,
        base_displacement_hidden_dim: int = 128,
        # [SV] ==============================================================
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

        # [SV] 新增字段的赋值。必须在 super().__init__() **之前** ——
        # PretrainedConfig 会把某些名字（temperature / top_k / max_length ...）
        # 当成自己的保留字段静默覆盖。这个坑在 stage-1 真实踩过：YAML 里写
        # temperature: 0.15，实际生效的是 1.0，全程无警告。所以这里刻意用了
        # contrastive_temperature 这个名字，其余也都加了前缀避开保留名。
        self.train_mode = train_mode
        self.latent_encoder_type = latent_encoder_type
        # dict 默认值不能直接写在签名里（可变默认参数会被所有实例共享），
        # 所以签名写 None、这里兜成空 dict。
        self.latent_encoder_kwargs = dict(latent_encoder_kwargs or {})
        self.latent_encoder_checkpoint_path = latent_encoder_checkpoint_path
        self.frozen_vision_tower_checkpoint_path = (
            frozen_vision_tower_checkpoint_path
        )
        self.recon_loss_weight = recon_loss_weight
        self.contrastive_loss_weight = contrastive_loss_weight
        self.contrastive_temperature = contrastive_temperature
        self.external_camera_index = external_camera_index
        self.external_num_cameras = int(external_num_cameras)
        self.latent_projector_mode = latent_projector_mode
        self.latent_drop_prob = latent_drop_prob
        self.freeze_latent_projector = freeze_latent_projector
        self.latent_pre_norm = latent_pre_norm

        # Base displacement: 双机底座位移感知（fold_quilt displacement checkpoint）
        self.base_displacement_enabled = base_displacement_enabled
        self.base_displacement_hidden_dim = base_displacement_hidden_dim

        super().__init__(**kwargs)
