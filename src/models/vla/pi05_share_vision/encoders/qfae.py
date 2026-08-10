"""QFAE（Query-based Feature AutoEncoder）编码器。

复用 stage-1 已训练好的组件 —— ``QueryEncoder`` / ``FeatureDecoder`` /
``ProjectionHead`` / ``info_nce`` 全部**直接 import**，不复制。这四个是纯
nn.Module（或纯函数），不依赖 SiglipQfaeModel 的任何实例状态，可以安全跨模型
复用；复制它们只会制造两份会各自漂移的实现。

与 stage-1 的唯一结构差异：**不含 vision tower**。stage-1 的 SiglipQfaeModel
自带一个 SigLIP backbone，这里改由 pi0.5 提供（共享且永久冻结），所以
``encode`` 直接吃 patch 特征。
"""

import logging
from typing import List, Literal, Optional, Sequence, Union

import torch
import torch.nn as nn
from torch import Tensor

# stage-1 的组件，直接复用。
from src.models.va.siglip_qfae.configuration_siglip_qfae import SiglipQfaeConfig
from src.models.va.siglip_qfae.modeling_siglip_qfae import (
    FeatureDecoder,
    ProjectionHead,
    QueryEncoder,
)

from . import register_latent_encoder
from .base import LatentEncoderBase

module_logger = logging.getLogger(__name__)


@register_latent_encoder("qfae")
class QfaeLatentEncoder(LatentEncoderBase):
    """用可学习 query 通过 cross-attention 把 patch 特征压成 M 个 latent。

    Args:
        siglip_dim: 输入 patch 特征的宽度（SigLIP so400m 是 1152）。
        num_patches: 一路相机的 patch 数。**这个值决定 decoder 的输出长度，
            必须与实际喂进来的特征长度一致**，否则重建 loss 会在 MSE 处报
            shape 错误。注意 pi0.5 会裁掉黑边（``remove_image_padding``
            默认 [48, 208] 即保留 160 个），所以传进来的应该是**裁剪后**的数量。
        num_query_tokens: 压缩后的 token 数。**类型决定编码模式**，与 stage-A
            的 ``SiglipQfaeConfig.num_query_tokens`` 语义完全一致：
              * int（如 16）        -> "joint"：一套共享 query 压缩 cat 起来的
                多相机序列，并给每路加一个可学习的 camera embedding 以区分来源。
              * list（如 [32,8,8]） -> "per_camera"：每路相机一套独立 query，
                长度可不同（头部 32、两个腕部各 8），输出在 M 维拼成 48。
            list 的长度必须等于 ``num_cameras``。
        num_cameras: 外部视角的相机路数。默认 3（head / left_wrist /
            right_wrist），与离线方案 ab_pair_spec 的 camera_mapping 对齐。
        contrastive_camera_mode: 对比 loss 用哪些相机的 latent。**只影响
            InfoNCE 那一路**——三路相机始终全部编码，全部 latent 都进 prefix，
            这个字段不改变这一点。
            "head" 只用第 0 路（头部）—— 当前默认，因为腕部特写会让正样本
            过于好认（stage-A 实测 contrastive_acc 第 1 步就 0.96）。
            "fuse" 把各路 pool 后融合，融合方式由 ``camera_fusion`` 决定。
            "joint" 是 "fuse" 的**废弃别名**，只为兼容 stage-A 旧 checkpoint 的
            config.json（那边曾用 joint 表示同一件事）。新配置请写 fuse ——
            joint 这个词在本仓库已经另指两件事：``train_mode: joint``（VLA 与
            编码器联合训练）和 int 型 ``num_query_tokens`` 的编码模式。
            ⚠️ 这个值决定 ``projection_head`` 的输入宽度，而那是要存进权重的：
            fuse+concat 训出来的 head 是 latent_dim×num_cameras（3456），
            head 模式是 latent_dim（1152）。用不匹配的组合加载 stage-A
            checkpoint 会让 projection_head 退回随机初始化（只 warning，
            见 ``load_stage1_weights``）。两者必须成套配。
        camera_fusion: "fuse" 模式下的融合方式，"mean" 或 "concat"。
            concat 会让 projection head 的输入宽度变成 latent_dim × num_cameras。
        latent_dim: latent 宽度。默认与 siglip_dim 相同 —— 只压 token 数不压
            宽度，这样 latent 仍活在 SigLIP 的特征空间里，
            ``copy_projector`` 那个初始化红利才成立。
        其余参数透传给 stage-1 的组件。
    """

    def __init__(
        self,
        siglip_dim: int = 1152,
        num_patches: int = 160,
        num_query_tokens: Union[int, Sequence[int]] = 16,
        num_cameras: int = 3,
        contrastive_camera_mode: Literal["head", "fuse", "joint"] = "head",
        camera_fusion: Literal["mean", "concat"] = "mean",
        latent_dim: int = 1152,
        encoder_depth: int = 4,
        decoder_depth: int = 4,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        proj_dim: int = 256,
        # 是否建 decoder。置 False 则 decode() 返回 None，模型自动跳过重建
        # loss —— 用于"只要压缩、不要重建约束"的消融。
        with_decoder: bool = True,
    ) -> None:
        super().__init__()

        # base 契约要求的属性，必须在 __init__ 结束前可读（模型据此建投影层）。
        self.latent_dim = latent_dim
        self.num_query_tokens = num_query_tokens
        self.num_patches = num_patches
        self.siglip_dim = siglip_dim
        self.num_cameras = int(num_cameras)

        # "joint" 是 stage-A 旧写法的别名，归一成 "fuse"。stage-A 的
        # SiglipQfaeConfig 做同样的归一，两侧从此只有 head/fuse 两个值。
        if contrastive_camera_mode == "joint":
            contrastive_camera_mode = "fuse"

        # 显式校验，不靠 Literal —— 类型标注在运行时不生效，而 frame_repr 里是
        # `if head / elif concat / else mean` 的结构：一个拼错的值不会报错，
        # 只会静默掉进 else 分支按 mean 融合。那种降级没有任何痕迹，比直接
        # 报错难查得多。
        if contrastive_camera_mode not in {"head", "fuse"}:
            raise ValueError(
                f"contrastive_camera_mode must be 'head' or 'fuse' "
                f"('joint' is a deprecated alias for 'fuse'); got "
                f"{contrastive_camera_mode!r}."
            )
        if camera_fusion not in {"mean", "concat"}:
            raise ValueError(
                f"camera_fusion must be 'mean' or 'concat'; got {camera_fusion!r}."
            )

        self.contrastive_camera_mode = contrastive_camera_mode
        self.camera_fusion = camera_fusion

        # 编码模式由 num_query_tokens 的类型推断，与 stage-A 逐字对应
        # （见 modeling_siglip_qfae.py 的同名逻辑）。
        if isinstance(num_query_tokens, (list, tuple)):
            if len(num_query_tokens) != self.num_cameras:
                raise ValueError(
                    f"num_query_tokens list length {len(num_query_tokens)} must equal "
                    f"num_cameras {self.num_cameras}; got {list(num_query_tokens)}."
                )
            self.encoding_mode = "per_camera"
            self.query_lengths = [int(x) for x in num_query_tokens]
        else:
            self.encoding_mode = "joint"
            self.query_lengths = [int(num_query_tokens)]

        # stage-1 的 QueryEncoder / FeatureDecoder 签名要求一个 SiglipQfaeConfig。
        # 这里现造一个只填相关字段的实例 —— 比复制那两个类的实现更稳（上游改了
        # 结构我们跟着走），代价是多一个看起来奇怪的 config 对象。
        # 注意不能传 num_query_tokens：那个字段在 stage-1 用来推断 per_camera /
        # joint 模式，而这里的 query 数是通过 QueryEncoder 的位置参数给的。
        cfg = SiglipQfaeConfig(
            latent_dim=latent_dim,
            encoder_depth=encoder_depth,
            decoder_depth=decoder_depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            proj_dim=proj_dim,
        )
        self._stage1_cfg = cfg

        # 结构与 stage-A 的 SiglipQfaeModel 逐层对应。
        if self.encoding_mode == "per_camera":
            # 每路相机一套独立的 encoder / decoder，query 长度可不同。
            self.encoders = nn.ModuleList(
                [
                    QueryEncoder(siglip_dim, self.query_lengths[i], cfg)
                    for i in range(self.num_cameras)
                ]
            )
            self.decoders = (
                nn.ModuleList(
                    [
                        FeatureDecoder(siglip_dim, num_patches, cfg)
                        for _ in range(self.num_cameras)
                    ]
                )
                if with_decoder
                else None
            )
            self.camera_embed = None
        else:
            # joint：一套共享 query 压缩 cat 起来的 num_cameras×N 序列。
            self.encoders = nn.ModuleList(
                [QueryEncoder(siglip_dim, self.query_lengths[0], cfg)]
            )
            self.decoders = (
                nn.ModuleList(
                    [FeatureDecoder(siglip_dim, num_patches * self.num_cameras, cfg)]
                )
                if with_decoder
                else None
            )
            # 可学习的每相机标记，加在 patch 特征上再 cat，让共享 query 能分辨
            # 一个 token 来自哪路相机。重建目标用**不带**标记的原特征。
            self.camera_embed = nn.Parameter(
                torch.randn(self.num_cameras, siglip_dim) * 0.02
            )

        # 对比分支的投影头。**只有一个**，作用在跨相机融合之后 —— 与 stage-A
        # 一致。放在编码器内部而不是模型里，是因为它的输入宽度取决于
        # latent_dim 和融合方式，属于编码器的实现细节。
        # concat 融合会把宽度乘上相机数，其余情况就是 latent_dim。
        if (
            self.encoding_mode == "per_camera"
            and contrastive_camera_mode == "fuse"
            and camera_fusion == "concat"
        ):
            frame_dim = latent_dim * self.num_cameras
        else:
            frame_dim = latent_dim
        self.projection_head = ProjectionHead(frame_dim, proj_dim)

    # ---- LatentEncoderBase 契约 ----------------------------------------
    def encode(self, feats_list: List[Tensor]) -> Tensor:
        """``[(B, N_patch, siglip_dim)] × num_cameras`` -> (B, M_total, latent_dim)

        per_camera 模式下各路独立编码后在 M 维 cat；joint 模式下先给每路加
        camera embedding 再 cat 成长序列，用一套 query 压一次。
        """
        if len(feats_list) != self.num_cameras:
            raise ValueError(
                f"encoder was built for num_cameras={self.num_cameras} but got "
                f"{len(feats_list)} feature tensors. The config's external camera "
                "count and the encoder's num_cameras must agree."
            )

        # dtype 对齐：pi0.5 的 keep_selected_params_float32 把 vision tower 的
        # patch/position embedding 钉成 fp32，而本编码器是按模型 dtype（可能
        # bf16）建的，所以特征进来时要转一次，否则 Linear 会报
        # "expected m1 and m2 to have the same dtype"。
        dtype = self.encoders[0].input_proj.weight.dtype
        feats_list = [f.to(dtype=dtype) for f in feats_list]

        if self.encoding_mode == "per_camera":
            # 顺序即相机顺序，decode 要按同样顺序切回去。
            return torch.cat(
                [self.encoders[i](feats_list[i]) for i in range(self.num_cameras)],
                dim=1,
            )

        # joint：加相机标记再 cat。标记只加在编码器的输入上，重建目标保持原样。
        tagged = [
            feats_list[i] + self.camera_embed[i].view(1, 1, -1).to(dtype=dtype)
            for i in range(self.num_cameras)
        ]
        return self.encoders[0](torch.cat(tagged, dim=1))

    def decode(self, latents: Tensor) -> Optional[List[Tensor]]:
        """(B, M_total, latent_dim) -> ``[(B, N_patch, siglip_dim)] × num_cameras``。

        per_camera 模式按 query_lengths 把 latent 切回各路，各自过自己的
        decoder。joint 模式只有一个 decoder，它一次重建出 num_cameras×N 的
        长序列，这里再按 num_patches 切成每路一份，好让模型侧的配对逻辑
        对两种模式统一。
        """
        if self.decoders is None:
            return None

        if self.encoding_mode == "per_camera":
            outs, start = [], 0
            for i, length in enumerate(self.query_lengths):
                outs.append(self.decoders[i](latents[:, start : start + length]))
                start += length
            return outs

        joint = self.decoders[0](latents)  # (B, num_cameras*N, siglip_dim)
        return list(joint.split(self.num_patches, dim=1))

    def frame_repr(self, latents: Tensor) -> Tensor:
        """(B, M_total, latent_dim) -> (B, proj_dim)，供 InfoNCE 用。

        覆写基类的默认实现（基类只做 mean-pool）。这里的顺序与 stage-A 一致：
        **先按相机分组各自 pool，再跨相机融合，最后过唯一的 projection head**。
        直接对整个 M_total 取平均是不对的 —— 那样 [32,8,8] 里头部相机会因为
        token 多而被隐式加权 32/48，而 "head" 模式本意是只看头部。

        projection head 的作用是把表征映射到一个专供对比 loss 的空间：InfoNCE
        算的是 ``z1 @ z2.T``，只有 L2 归一化后这个内积才是余弦相似度、
        temperature 才有一致尺度。更重要的是它隔开了两个目标 —— "判断两个视图
        是否同一帧" 需要的信息（如随机裁剪的偏移量）对下游策略无用甚至有害，
        有了 head 这些痕迹可以留在 head 里，latent 保持干净。训练完 head 即丢弃，
        进 prefix 的始终是 ``encode`` 的输出。
        """
        pooled = self._pool_per_camera(latents)

        if self.encoding_mode == "joint":
            # joint 只有一套 latent，本身已经融合了所有相机。
            return self.projection_head(pooled[0])

        if self.contrastive_camera_mode == "head":
            # 只用第 0 路（头部）。腕部特写会让正样本过于好认。
            frame = pooled[0]
        elif self.camera_fusion == "concat":
            frame = torch.cat(pooled, dim=-1)
        else:
            frame = torch.stack(pooled, dim=1).mean(dim=1)
        return self.projection_head(frame)

    def _pool_per_camera(self, latents: Tensor) -> List[Tensor]:
        """按相机把 latent 切开，各自在 token 维 mean-pool -> ``[(B, latent_dim)]``。

        切分依据是 ``query_lengths``，与 ``encode`` 的 cat 顺序严格对应。
        """
        if self.encoding_mode == "joint":
            return [latents.mean(dim=1)]
        pooled, start = [], 0
        for length in self.query_lengths:
            pooled.append(latents[:, start : start + length].mean(dim=1))
            start += length
        return pooled

    # ---- stage-1 权重加载 ------------------------------------------------
    def load_stage1_weights(self, ckpt_path: str) -> None:
        """从 stage-1 的 checkpoint 加载全部 encoder / decoder / projection head。

        本类的子模块布局与 stage-A 的 ``SiglipQfaeModel`` 逐层同名
        （``encoders.{i}.*`` / ``decoders.{i}.*`` / ``projection_head.*`` /
        ``camera_embed``），所以可以整体对拷，不需要逐路挑选。这也是"完全复刻
        stage-A"的直接好处：stage-A 训出来的编码器能原样搬过来接着用。

        ⚠️ 形状必须完全匹配：如果 ``num_query_tokens`` / ``num_patches`` /
        ``latent_dim`` / ``num_cameras`` 与 stage-1 训练时不同，会在
        ``load_state_dict`` 处报错 —— 这是有意的，静默跳过不匹配的权重会退化成
        随机初始化而不留痕迹。
        """
        from pathlib import Path

        from safetensors.torch import load_file

        root = Path(ckpt_path)
        shards = sorted(root.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"no *.safetensors found under {ckpt_path}")

        full_sd = {}
        for shard in shards:
            full_sd.update(load_file(shard))

        def collect(prefix: str) -> dict:
            return {
                k[len(prefix):]: v
                for k, v in full_sd.items()
                if k.startswith(prefix)
            }

        # strict=True：缺 key 或多 key 都报错。仿 SiglipFeatureExtractor.
        # _load_vision_weights 的做法 —— 加载失败必须响，不能静默退化成随机初始化。
        loaded = []
        for i in range(len(self.encoders)):
            enc_sd = collect(f"encoders.{i}.")
            if not enc_sd:
                raise RuntimeError(
                    f"found no 'encoders.{i}.*' keys in {ckpt_path}. This encoder was "
                    f"built with num_cameras={self.num_cameras} in "
                    f"'{self.encoding_mode}' mode, so it expects "
                    f"{len(self.encoders)} query encoder(s) in the checkpoint."
                )
            self.encoders[i].load_state_dict(enc_sd, strict=True)
        loaded.append(f"{len(self.encoders)}x encoder")

        if self.decoders is not None:
            for i in range(len(self.decoders)):
                dec_sd = collect(f"decoders.{i}.")
                if not dec_sd:
                    raise RuntimeError(
                        f"with_decoder=True but no 'decoders.{i}.*' keys in {ckpt_path}."
                    )
                self.decoders[i].load_state_dict(dec_sd, strict=True)
            loaded.append(f"{len(self.decoders)}x decoder")

        # projection head 只服务对比 loss，训完即丢，**不影响 latent**。所以这里
        # 是唯一容许不匹配的一组：
        #   * stage-1 若是纯重建跑的（contrastive_weight=0）就没有这组权重；
        #   * 宽度还取决于 stage-1 的融合方式 —— joint+concat 是 latent_dim×
        #     num_cameras（3456），而 head 模式是 latent_dim（1152）。用 head
        #     模式接一个 concat 训出来的 checkpoint 是完全合理的做法。
        # 两种情况都保留随机初始化并出一条 warning，不阻断加载。encoder /
        # decoder 那边仍然 strict —— 它们决定 latent，静默错配必须响。
        proj_sd = collect("projection_head.")
        if not proj_sd:
            module_logger.warning(
                "no 'projection_head.*' in %s (stage-1 likely ran reconstruction-only); "
                "keeping random init. Harmless: the head only feeds the contrastive "
                "loss and is discarded after training.",
                ckpt_path,
            )
        else:
            try:
                self.projection_head.load_state_dict(proj_sd, strict=True)
                loaded.append("projection_head")
            except RuntimeError as exc:
                module_logger.warning(
                    "projection_head shape mismatch, keeping random init (%s). This is "
                    "expected when stage-1 used a different contrastive fusion -- e.g. "
                    "fuse+concat gives latent_dim*num_cameras while head mode gives "
                    "latent_dim. Only the contrastive branch's starting point changes; "
                    "latents are unaffected.",
                    str(exc).split("\n")[0],
                )

        if self.camera_embed is not None and "camera_embed" in full_sd:
            with torch.no_grad():
                self.camera_embed.copy_(full_sd["camera_embed"])
            loaded.append("camera_embed")

        module_logger.info(
            "loaded stage-1 weights from %s: %s", ckpt_path, ", ".join(loaded)
        )
