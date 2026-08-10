"""可插拔 latent 编码器的统一接口。

设计动机：后续会尝试多种"把一路外部视角压成少量 token"的方案，编码器不能写死
在模型里。所以这里定义一个最小契约，模型主体只依赖这个契约，换方案时新增一个
``encoders/xxx.py`` 并注册即可，modeling 一行不改。

契约刻意做得很窄 —— 只有 ``latent_dim`` / ``encode`` / ``decode`` 三项。
vision tower 不在契约里：它由 pi0.5 提供并且永久冻结，编码器拿到的已经是
patch 特征，不该自己再建一个 backbone。
"""

from abc import ABC, abstractmethod
from typing import List, Optional

import torch.nn as nn
from torch import Tensor


class LatentEncoderBase(nn.Module, ABC):
    """把一路相机的 SigLIP patch 特征压成 M 个 latent token。

    子类必须提供：
      * ``latent_dim``  —— 单个 latent 向量的宽度。模型据此建 1152->2048 那个
        投影层，所以它必须在 ``__init__`` 结束时就可读（不能等到第一次 forward）。
      * ``encode``      —— 压缩本身。

    子类可选提供：
      * ``decode``      —— 从 latent 重建 patch 特征，用于自监督重建 loss。
        **默认返回 None，表示本编码器不支持重建**；此时模型会自动跳过 recon
        loss 而不是报错。这是"可插拔"的核心让步：不是每种压缩方案都是
        autoencoder（例如纯 pooling 或纯 attention-select 就没有解码这一步）。
      * ``frame_repr``  —— 把 latent 池化成一个帧级向量，用于对比 loss。
        默认对 token 维取平均，多数方案够用。

    注意 ``M``（latent 个数）**不在契约里**，由 ``encode`` 的输出 shape 决定，
    模型侧现读。这样换一个压缩率不同的编码器不需要改 config，也不需要重建
    checkpoint —— 下游的 att_masks 是 Python list、序列长度从 tensor 读，
    本来就是变长友好的。
    """

    #: 单个 latent 向量的宽度。子类必须在 __init__ 里设置。
    latent_dim: int

    @abstractmethod
    def encode(self, feats_list: List[Tensor]) -> Tensor:
        """``[(B, N_patch, D_siglip)] × num_cameras`` -> (B, M_total, latent_dim)

        Args:
            feats_list: **按相机分路**的 SigLIP patch 特征，长度 = 外部视角的
                相机数。单相机就是长度 1 的 list。由 pi0.5 那个**冻结且共享**的
                vision tower 产出，所以这里不需要（也不应该）再跑 backbone。

                收 list 而不是单个张量，是因为 stage-A 的 per-camera 模式给每路
                相机一套**独立且长度不同**的 query（如 [32, 8, 8]）。把三路先
                cat 成一个张量再传进来就丢掉了分界，那种长度差异也就表达不出来。
        Returns:
            latent token，已按相机顺序在 M 维上拼好。M_total 可以是任意正整数
            （[32,8,8] -> 48），且允许不同编码器不同 —— 模型侧从 shape 现读，
            不查 config。
        """
        raise NotImplementedError

    def decode(self, latents: Tensor) -> Optional[List[Tensor]]:
        """(B, M_total, latent_dim) -> ``[(B, N_patch, D_siglip)] × num_cameras``，或 None。

        返回值与 ``encode`` 的入参逐路对应，模型按位置和 feats_list 配对算 MSE。

        返回 None 表示本编码器不做重建，模型会跳过 recon loss。
        默认实现就是 None，所以非 autoencoder 方案什么都不用写。
        """
        return None

    def frame_repr(self, latents: Tensor) -> Tensor:
        """(B, M_total, latent_dim) -> (B, D_proj)，供对比 loss 用。

        默认对 token 维平均池化。子类如果有更合适的读出方式（例如先按相机分组
        再只取头部相机、或过一个 projection head），覆写这个方法。

        注意输出宽度**不必**等于 latent_dim —— 对比 loss 只在这个空间里算，
        进 prefix 的是 ``encode`` 的输出而不是这里的返回值。
        """
        return latents.mean(dim=1)
