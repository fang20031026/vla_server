"""
PolicyWithEncoder: Pi05 推理 + QFAE encoder 并行分支。

Encoder 在三路相机的 SigLIP forward 完成时立即启动（后台线程），与 pi05 的
语言 embedding、transformer 和去噪循环并行执行。Actions 出来后等待 encoder
完成（大概率已完成），将 actions 和 latents 一起返回给 client。

时序（实测）:
  t=0     三相机 SigLIP forward
  t=13    完成，触发回调 → 提交 encoder 到后台线程（6.4ms）
          同时主线程继续：语言 embedding → transformer → 去噪循环（80ms）
  t=19.4  【encoder 完成】
  t=93    去噪循环完成，actions 出来
          等待 encoder：future.result() 立即返回（不阻塞）
          打包 {actions, latents} 返回

  总延迟 93ms（SigLIP 13ms + pi05后续 80ms），encoder 6.4ms 被完全隐藏。
"""

from __future__ import annotations

import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.serving.policy import BasePolicy

logger = logging.getLogger(__name__)


class PolicyWithEncoder(BasePolicy):
    """
    Sender-side wrapper: Pi05 + parallel QFAE encoder.

    Encoder runs in background thread, starting immediately after SigLIP forward.
    Pi05's main inference (denoising loop) continues unblocked. Both branches
    share the same SigLIP forward; encoder receives raw vision_tower output
    (256 tokens × 1152-dim, before projector, uncropped).

    Encoder failures are non-fatal: actions always return, latents become None.
    """

    def __init__(
        self,
        base_policy: BasePolicy,
        encoder_checkpoint: str,
        device: str = "cuda",
    ):
        self.base_policy = base_policy
        self.device = device

        # 加载 encoder（QueryEncoder only，不含 SigLIP / decoders / proj head）
        self.encoder = self._load_encoder(encoder_checkpoint)

        # 单线程池：GPU 串行执行，多线程无收益
        self._encoder_pool = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="qfae-encoder"
        )
        self._encoder_future = None
        self._encode_calls = 0

        # 注册回调：三路 SigLIP 完成时触发
        model = self.base_policy._model
        model._collect_vision_features = True  # 开关：让 embed_prefix 收集 features
        model._on_vision_features = self._on_vision_features

        # 预热后台线程的 CUDA context，消除首次推理时的警告
        self._warmup_encoder_thread()

        logger.info(
            f"PolicyWithEncoder initialized: encoder from {encoder_checkpoint}, "
            f"parallel mode enabled"
        )

    @property
    def metadata(self):
        """代理到 base_policy 的 metadata"""
        return self.base_policy.metadata

    def _load_encoder(self, checkpoint: str):
        """
        加载导出的 QFAE encoder（使用 checkpoint 自带的推理定义）。

        Encoder checkpoint 结构：
            qfae_encoder/
            ├── config.json
            ├── model.safetensors
            └── qfae_encoder_inference.py  # 自包含推理代码

        输入：三路相机的 vision_tower 原始输出 [(B,256,1152), ...]
        输出：压缩后的 latents (48, 1152) float32
        """
        import importlib.util

        checkpoint_path = Path(checkpoint)
        if not checkpoint_path.is_dir():
            raise FileNotFoundError(f"Encoder checkpoint not found: {checkpoint_path}")

        # 从 checkpoint 目录加载推理模块
        inference_file = checkpoint_path / "qfae_encoder_inference.py"
        if not inference_file.exists():
            raise FileNotFoundError(
                f"Encoder inference code not found: {inference_file}\n"
                f"导出 encoder 时应该包含 qfae_encoder_inference.py"
            )

        # 动态加载模块
        spec = importlib.util.spec_from_file_location(
            "_qfae_encoder_inference", inference_file
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_qfae_encoder_inference"] = mod
        spec.loader.exec_module(mod)

        # 使用模块提供的加载函数
        encoder = mod.load_exported_encoder(checkpoint_path, device=self.device)
        encoder.eval()
        encoder.requires_grad_(False)

        logger.info(
            f"Loaded QFAE encoder from {checkpoint}: "
            f"tokens_per_group={encoder.num_query_tokens} "
            f"(total {sum(encoder.num_query_tokens)}), "
            f"latent_dim={encoder.latent_dim}"
        )

        # Wrapper: 适配 PolicyWithEncoder 的接口
        class EncoderWrapper:
            def __init__(self, encoder):
                self.encoder = encoder
                self.tokens_per_group = encoder.num_query_tokens

            @torch.inference_mode()
            def encode_from_features(self, vision_features: list[torch.Tensor]) -> torch.Tensor:
                """
                vision_features: [(B,256,1152), (B,256,1152), (B,256,1152)]
                    三路相机的 vision_tower 原始输出
                返回: (total_tokens, latent_dim) float32
                """
                # ExportedQfaeEncoder.forward 接受 list[Tensor]，返回 (B, M, D)
                latents = self.encoder(vision_features)
                return latents.squeeze(0)  # (M, D) if B=1

        return EncoderWrapper(encoder)

    def _warmup_encoder_thread(self):
        """预热后台线程的 CUDA context，避免首次推理时的警告。"""
        def init_cuda():
            import torch
            # 在后台线程执行一次简单的 CUDA 操作，建立 context
            _ = torch.zeros(1, device=self.device)

        # 同步执行，确保预热完成
        self._encoder_pool.submit(init_cuda).result()
        logger.info("Encoder thread CUDA context initialized")

    def _on_vision_features(self, vision_features: list[torch.Tensor]):
        """
        回调：三路 SigLIP 完成时被 Pi05Model.embed_prefix 调用。

        立即提交 encoder 到后台线程，主线程不阻塞，继续去噪循环。
        在 pi05 主线程内调用，异常已由调用方捕获，不需要再 try-except。
        """
        # Clone 避免主线程后续修改影响 encoder 线程
        cloned = [f.detach().clone() for f in vision_features]

        # 提交到后台，立即返回 future
        self._encoder_future = self._encoder_pool.submit(
            self._encode_safe, cloned
        )

    def _encode_safe(self, vision_features: list[torch.Tensor]) -> np.ndarray | None:
        """
        Encoder 线程执行。独立的异常边界，出错返回 None 而不是崩溃。
        """
        try:
            import time
            t0 = time.perf_counter()

            latents = self.encoder.encode_from_features(vision_features)
            latents_np = latents.cpu().numpy().astype(np.float32)

            elapsed_ms = (time.perf_counter() - t0) * 1000
            # 前几帧慢是这个线程首次建立 CUDA context + kernel 预热，属正常，
            # 不报警以免掩盖真正的性能问题。稳态实测约 6ms。
            self._encode_calls += 1
            if self._encode_calls > 3 and elapsed_ms > 50:
                logger.warning(
                    "Encoder slow: %.1fms (steady state ~6ms). "
                    "Check GPU contention; latents may start dropping.",
                    elapsed_ms,
                )

            return latents_np  # (48, 1152) float32

        except Exception:
            logger.exception("Encoder error (non-fatal; will return None latents)")
            return None

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        """
        主推理入口。

        并行执行：
          - Pi05 主线程：SigLIP → projector → transformer → denoise → actions
          - Encoder 后台线程：启动于 SigLIP 完成时，6.4ms 后完成

        Actions 出来时等待 encoder（timeout 50ms，正常 <1ms 因为早就完成了）。
        Encoder 失败或超时时 latents 为 None，actions 照常返回。
        """
        self._encoder_future = None  # 每次 infer 都重置

        # Pi05 主推理（内部会触发 _on_vision_features → 启动 encoder）
        result = self.base_policy.infer(obs)

        # Actions 出来了，等待 encoder 完成
        latents = None
        if self._encoder_future is not None:
            try:
                # 超时 50ms：正常 encoder 6.4ms 早完成，超时说明 GPU 争用或异常
                latents = self._encoder_future.result(timeout=0.05)
                if latents is None:
                    logger.warning(
                        "Encoder returned None (check error logs above); "
                        "latents will be missing this frame"
                    )
            except TimeoutError:
                logger.error(
                    "Encoder timeout (>50ms), frame will have no latents. "
                    "Expected ~6ms; check GPU load or model configuration."
                )
            except Exception:
                logger.exception("Failed to retrieve encoder result")

        result["qfae_latents"] = latents
        return result

    def reset(self):
        """透传给 base policy"""
        self.base_policy.reset()
