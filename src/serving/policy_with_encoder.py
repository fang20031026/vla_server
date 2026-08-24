"""Pi0.5 inference with a parallel sender-side QFAE encoder branch.

After all camera SigLIP features are ready, the callback records a CUDA event
and submits QFAE work to a dedicated non-default CUDA stream. The Pi0.5 thread
continues with language embedding, transformer, and denoising on its current
stream. The two results are joined before returning one actions/latents bundle.

Actual overlap is hardware- and workload-dependent: separate streams make
concurrent execution possible, but GPU resource contention can still serialize
or slow some kernels. Encoder failures and timeouts degrade to actions-only.
"""

from __future__ import annotations

import logging
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.serving.policy import BasePolicy

logger = logging.getLogger(__name__)



@dataclass(frozen=True)
class _EncoderResult:
    inference_id: int
    latents: np.ndarray | None
    gpu_ms: float | None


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

        self._encoder_device = next(self.encoder.encoder.parameters()).device
        if self._encoder_device.type != "cuda":
            raise ValueError(
                "PolicyWithEncoder requires a CUDA encoder for stream parallelism; "
                f"got {self._encoder_device}."
            )
        self._encoder_stream = torch.cuda.Stream(device=self._encoder_device)

        # The worker enqueues QFAE kernels onto _encoder_stream while the main
        # thread continues enqueueing Pi0.5 kernels onto its current stream.
        self._encoder_pool = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="qfae-encoder",
        )
        self._encoder_future: Future[_EncoderResult] | None = None
        self._outstanding_encoder_future: Future[_EncoderResult] | None = None
        self._inference_id = 0
        self._active_inference_id = 0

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

    def _begin_inference(self) -> int:
        self._inference_id += 1
        self._active_inference_id = self._inference_id
        self._encoder_future = None
        return self._active_inference_id

    def warm_up(self, num_iterations: int = 3) -> None:
        """在 encoder callback 安装后整体预热 pi05 与 encoder 两条分支。

        启动阶段不使用运行时的 50ms encoder timeout：首次 CUDA kernel 初始化
        或 torch.compile 可能很慢，但应在开始接收真机观测前完整跑通。callback
        没触发或 encoder 返回 None 都视为部署配置错误，直接阻止服务带病启动。
        """
        logger.info("Beginning Pi05 + QFAE encoder warm-up...")
        with torch.inference_mode():
            for iteration in range(num_iterations):
                inference_id = self._begin_inference()
                obs = self.base_policy._processor.generate_mock_observation()
                self.base_policy.infer(obs)

                encoder_future = self._encoder_future
                if encoder_future is None:
                    raise RuntimeError(
                        "QFAE encoder warm-up callback was not triggered. "
                        "The Pi05 model did not expose vision features."
                    )
                encoder_result = encoder_future.result()
                if encoder_result.inference_id != inference_id:
                    raise RuntimeError(
                        "QFAE encoder warm-up returned a result for the wrong "
                        f"inference: expected {inference_id}, got "
                        f"{encoder_result.inference_id}."
                    )
                if encoder_result.latents is None:
                    raise RuntimeError(
                        f"QFAE encoder warm-up failed at iteration {iteration + 1}."
                    )
                if self._outstanding_encoder_future is encoder_future:
                    self._outstanding_encoder_future = None
        logger.info("Finished Pi05 + QFAE encoder warm-up")

    def _load_encoder(self, checkpoint: str):
        """
        加载导出的 QFAE encoder（使用 checkpoint 自带的推理定义）。

        Encoder checkpoint 结构：
            qfae_encoder/
            ├── config.json
            ├── model.safetensors
            └── qfae_encoder_inference.py  # 自包含推理代码

        输入：三路相机的 vision_tower 原始输出 [(B,256,1152), ...]
        输出：压缩后的 latents (num_query_tokens, latent_dim) float32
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

    def _warmup_encoder_thread(self) -> None:
        """Initialize the worker thread and its dedicated CUDA stream."""

        def init_cuda() -> None:
            with torch.cuda.device(self._encoder_device):
                with torch.cuda.stream(self._encoder_stream):
                    _ = torch.zeros(1, device=self._encoder_device)
                self._encoder_stream.synchronize()

        self._encoder_pool.submit(init_cuda).result()
        logger.info(
            "Encoder worker initialized on dedicated CUDA stream %s",
            self._encoder_stream.cuda_stream,
        )

    @torch.compiler.disable
    def _on_vision_features(self, vision_features: list[torch.Tensor]) -> None:
        """Submit this inference's SigLIP features to the encoder CUDA stream."""

        pending = self._outstanding_encoder_future
        if pending is not None and not pending.done():
            logger.error(
                "Previous QFAE encoder job is still running; skipping inference %s "
                "instead of building an unbounded encoder queue.",
                self._active_inference_id,
            )
            return

        features = tuple(feature.detach() for feature in vision_features)
        if not features:
            return
        if any(feature.device != self._encoder_device for feature in features):
            devices = sorted({str(feature.device) for feature in features})
            raise RuntimeError(
                "SigLIP features and QFAE encoder must be on the same CUDA device; "
                f"features={devices}, encoder={self._encoder_device}."
            )

        # The producer event makes the cross-stream dependency explicit. The
        # main stream does not wait for the encoder and continues with Pi0.5.
        producer_stream = torch.cuda.current_stream(device=self._encoder_device)
        features_ready = torch.cuda.Event()
        features_ready.record(producer_stream)

        # The Future keeps Python references alive; record_stream additionally
        # protects the underlying CUDA allocations from premature reuse.
        for feature in features:
            feature.record_stream(self._encoder_stream)

        encoder_future = self._encoder_pool.submit(
            self._encode_safe,
            self._active_inference_id,
            features,
            features_ready,
        )
        self._encoder_future = encoder_future
        self._outstanding_encoder_future = encoder_future

    def _encode_safe(
        self,
        inference_id: int,
        vision_features: tuple[torch.Tensor, ...],
        features_ready: torch.cuda.Event,
    ) -> _EncoderResult:
        """Run QFAE on its CUDA stream; failures never block Pi0.5 actions."""

        try:
            wall_start = time.perf_counter()
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)

            with torch.cuda.device(self._encoder_device):
                with torch.cuda.stream(self._encoder_stream):
                    self._encoder_stream.wait_event(features_ready)
                    start_event.record(self._encoder_stream)
                    latents = self.encoder.encode_from_features(list(vision_features))
                    end_event.record(self._encoder_stream)

                # Synchronize only the encoder branch. The Pi0.5 main stream is
                # independent and continues unless infer() has reached its join.
                end_event.synchronize()
                gpu_ms = float(start_event.elapsed_time(end_event))

            latents_np = (
                latents.detach()
                .to(device="cpu", dtype=torch.float32)
                .numpy()
            )
            wall_ms = (time.perf_counter() - wall_start) * 1000.0

            logger.debug(
                "QFAE encoder inference_id=%s wall=%.2fms gpu=%.2fms stream=%s",
                inference_id,
                wall_ms,
                gpu_ms,
                self._encoder_stream.cuda_stream,
            )
            return _EncoderResult(inference_id, latents_np, gpu_ms)

        except Exception:
            logger.exception(
                "Encoder error for inference %s (non-fatal; returning no latents)",
                inference_id,
            )
            return _EncoderResult(inference_id, None, None)

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Run Pi0.5 and QFAE concurrently after their shared SigLIP prefix."""

        inference_id = self._begin_inference()
        pi05_start = time.perf_counter()

        # embed_prefix triggers _on_vision_features. The callback places QFAE
        # work on _encoder_stream; this thread continues on the Pi0.5 stream.
        result = self.base_policy.infer(obs)
        pi05_ms = (time.perf_counter() - pi05_start) * 1000.0

        latents = None
        encoder_gpu_ms = None
        join_start = time.perf_counter()
        encoder_future = self._encoder_future
        if encoder_future is None:
            logger.warning(
                "No QFAE encoder job for inference %s; returning actions only.",
                inference_id,
            )
        else:
            try:
                encoder_result = encoder_future.result(timeout=0.05)
                if encoder_result.inference_id != inference_id:
                    logger.error(
                        "Dropping mismatched QFAE result: expected inference %s, "
                        "got %s.",
                        inference_id,
                        encoder_result.inference_id,
                    )
                else:
                    latents = encoder_result.latents
                    encoder_gpu_ms = encoder_result.gpu_ms
                    if latents is None:
                        logger.warning(
                            "Encoder returned no latents for inference %s; "
                            "actions are unaffected.",
                            inference_id,
                        )
                if self._outstanding_encoder_future is encoder_future:
                    self._outstanding_encoder_future = None
            except TimeoutError:
                cancelled = encoder_future.cancel()
                if cancelled and self._outstanding_encoder_future is encoder_future:
                    self._outstanding_encoder_future = None
                logger.error(
                    "Encoder timeout for inference %s (>50ms, cancelled=%s); "
                    "returning actions without latents.",
                    inference_id,
                    cancelled,
                )
            except Exception:
                if self._outstanding_encoder_future is encoder_future:
                    self._outstanding_encoder_future = None
                logger.exception(
                    "Failed to retrieve encoder result for inference %s",
                    inference_id,
                )

        join_ms = (time.perf_counter() - join_start) * 1000.0
        logger.debug(
            "Parallel inference id=%s pi05=%.2fms encoder_gpu_ms=%s join=%.2fms",
            inference_id,
            pi05_ms,
            encoder_gpu_ms,
            join_ms,
        )

        result["qfae_latents"] = latents
        return result

    def reset(self):
        """透传给 base policy"""
        self.base_policy.reset()
