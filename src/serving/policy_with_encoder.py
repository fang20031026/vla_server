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
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.serving.policy import BasePolicy

logger = logging.getLogger(__name__)

# QueryEncoder 的定义在训练仓库里，推理侧没有副本。
# 从环境变量读取，默认值仅用于开发环境。
TRAINING_REPO = Path(os.getenv(
    "TRAINING_REPO",
    "/kpfs-intern/frank/robot-learning-framework-aug-siglip-qfae"
))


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

        logger.info(
            f"PolicyWithEncoder initialized: encoder from {encoder_checkpoint}, "
            f"parallel mode enabled"
        )

    def _load_encoder(self, checkpoint: str):
        """
        加载导出的 QFAE encoder。

        输入：三路相机的 vision_tower 原始输出 [(B,256,1152), ...]
        输出：压缩后的 latents (48, 1152) float32
        """
        # 训练仓库和 vla_server 都有顶层包 `src`，先加载的那个会占住这个名字，
        # 单纯 sys.path.insert 无法让 `import src.models.va...` 解析到训练仓库
        # （Python 不会因路径变化重新解析已导入的包）。所以按文件路径直接加载
        # 所需模块，避开包名冲突。
        config, QueryEncoder = self._import_from_training_repo()

        config = config.from_pretrained(checkpoint)
        encoders, input_dim = self._load_encoder_weights(
            Path(checkpoint), config, QueryEncoder
        )
        encoders.to(self.device)
        encoders.eval()
        encoders.requires_grad_(False)
        # dtype 不在这里硬编码：pi05 的 keep_selected_params_float32 让
        # vision_tower 的输出实测为 float32（尽管 torch_dtype=bfloat16）。
        # 编码时按实际输入 dtype 对齐，避免二者不一致。

        logger.info(
            f"Loaded QFAE encoder: tokens_per_group={config.num_query_tokens} "
            f"(total {sum(config.num_query_tokens)}), "
            f"input_dim={input_dim}, output_dim={config.latent_dim}"
        )

        # Wrapper: 把三个 per-camera encoder 包成一次调用
        class EncoderWrapper:
            def __init__(self, encoders, tokens_per_group):
                self.encoders = encoders
                self.tokens_per_group = tokens_per_group

            @torch.inference_mode()
            def encode_from_features(self, vision_features: list[torch.Tensor]) -> torch.Tensor:
                """
                vision_features: [(B,256,1152), (B,256,1152), (B,256,1152)]
                    三路相机的 vision_tower 原始输出，顺序与 tokens_per_group 对应
                返回: (total_tokens, 1152) float32，row-major 拍平顺序
                """
                if len(vision_features) != len(self.tokens_per_group):
                    raise ValueError(
                        f"Expected {len(self.tokens_per_group)} cameras, "
                        f"got {len(vision_features)}"
                    )

                # 对齐 encoder 权重到输入 dtype（float32 or bfloat16）
                target_dtype = vision_features[0].dtype
                if self.encoders[0].input_proj.weight.dtype != target_dtype:
                    self.encoders.to(target_dtype)

                outputs = []
                for cam_idx, (feats, n_queries) in enumerate(
                    zip(vision_features, self.tokens_per_group)
                ):
                    # feats: (B, 256, 1152) -> latents_cam: (B, n_queries, 1152)
                    latents_cam = self.encoders[cam_idx](feats)
                    outputs.append(latents_cam)

                # 拼接成 (B, total_tokens, 1152)，squeeze batch 维
                return torch.cat(outputs, dim=1).squeeze(0)  # (48, 1152) if B=1

        return EncoderWrapper(encoders, config.num_query_tokens)

    def _import_from_training_repo(self):
        """加载训练仓库的 siglip_qfae 模块，避开与本仓库 `src` 的包名冲突。

        这些模块内部用相对导入（`from .configuration_siglip_qfae import ...`），
        因此必须提供真实的包上下文，不能单文件加载。做法是以一个不冲突的别名
        （`_qfae_ext`）把该目录注册成一个包，再在其下加载两个子模块。
        """
        import importlib.util
        import types

        base = Path(TRAINING_REPO) / "src/models/va/siglip_qfae"
        if not base.is_dir():
            raise FileNotFoundError(f"siglip_qfae source not found: {base}")

        pkg_name = "_qfae_ext"
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(base)]        # 让相对导入能在此目录内解析
            pkg.__package__ = pkg_name
            sys.modules[pkg_name] = pkg

        def load(mod_stem):
            full = f"{pkg_name}.{mod_stem}"
            if full in sys.modules:
                return sys.modules[full]
            spec = importlib.util.spec_from_file_location(
                full, base / f"{mod_stem}.py"
            )
            mod = importlib.util.module_from_spec(spec)
            sys.modules[full] = mod           # 先注册，供相对导入回查
            spec.loader.exec_module(mod)
            return mod

        cfg_mod = load("configuration_siglip_qfae")
        model_mod = load("modeling_siglip_qfae")
        return cfg_mod.SiglipQfaeConfig, model_mod.QueryEncoder

    def _load_encoder_weights(self, checkpoint: Path, config, QueryEncoder):
        """手动加载 encoder 权重，等价于 load_qfae_encoders 的核心逻辑"""
        from safetensors import safe_open

        # 查找 safetensors shards
        shards = sorted(checkpoint.glob("model*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No model*.safetensors in {checkpoint}")

        # 推断输入维度（从 encoders.0.input_proj.weight）
        probe_key = "encoders.0.input_proj.weight"
        input_dim = None
        for shard in shards:
            with safe_open(shard, framework="pt", device="cpu") as h:
                if probe_key in h.keys():
                    shape = h.get_slice(probe_key).get_shape()
                    input_dim = int(shape[1])  # (latent_dim, input_dim)
                    break

        if input_dim is None:
            raise ValueError(f"{checkpoint} 不含 {probe_key}")

        # 构建 encoders（三个相机各一个 QueryEncoder）
        encoders = torch.nn.ModuleList([
            QueryEncoder(input_dim, n_queries, config)
            for n_queries in config.num_query_tokens
        ])

        # 严格双向加载每个 encoder 的权重
        for position, encoder in enumerate(encoders):
            prefix = f"encoders.{position}."
            expected_keys = set(encoder.state_dict().keys())
            state = {}

            for shard in shards:
                with safe_open(shard, framework="pt", device="cpu") as h:
                    for key in h.keys():
                        if key.startswith(prefix):
                            name = key[len(prefix):]
                            if name in expected_keys:
                                state[name] = h.get_tensor(key)

            if set(state.keys()) != expected_keys:
                missing = expected_keys - set(state.keys())
                unexpected = set(state.keys()) - expected_keys
                raise ValueError(
                    f"Encoder {position} weight mismatch. "
                    f"Missing: {missing}, Unexpected: {unexpected}"
                )

            encoder.load_state_dict(state, strict=True)

        return encoders, input_dim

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
