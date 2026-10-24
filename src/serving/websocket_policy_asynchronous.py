"""Asynchronous WebSocket policy server backed by shared-memory buffers.

This module implements a simple two-role WebSocket server:
- sender: pushes observations into shared memory
- receiver: receives broadcasted actions from shared memory

A separate process (`SubAndPubWorker`) handles WebSocket I/O while the parent
process runs model inference and writes actions back to shared memory.
"""

from __future__ import annotations

import asyncio
import logging
import multiprocessing as mp
import threading
import time
from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory
from typing import Any

import numpy as np
import websockets

from src.serving import msgpack_numpy
from src.serving.policy import BasePolicy
from src.utils.logging import setup_logging

module_logger = logging.getLogger(__name__)

# Global lock for shared memory synchronization.
_mp_lock = mp.Lock()

# Default buffer configuration.
HEAD_IMG_SIZE = (3, 224, 224)
LEFT_IMG_SIZE = (3, 224, 224)
RIGHT_IMG_SIZE = (3, 224, 224)
STATE_SIZE = (34,)
MODEL_ACTION_DIM = 31
FULL_ACTION_DIM = 34
ACTION_SIZE = (32, FULL_ACTION_DIM)
PROMPT_SIZE = 128
USE_PROMPT = True

# Pi05-QFAE external-view latents. Only allocated when use_qfae_latents is set,
# so pi0/pi05/lumo1 servers are byte-for-byte unaffected.
# Fallback defaults for direct server construction. serve_policy.py normally
# passes a shape resolved from encoder/checkpoint config or shell fallback.
QFAE_NUM_LATENTS = 48
QFAE_LATENT_DIM = 1152


@dataclass
class BufferConfig:
    """Configuration for shared memory buffers."""

    head_img_size: tuple[int, ...] = HEAD_IMG_SIZE
    left_img_size: tuple[int, ...] = LEFT_IMG_SIZE
    right_img_size: tuple[int, ...] = RIGHT_IMG_SIZE
    state_size: tuple[int, ...] = STATE_SIZE
    action_size: tuple[int, ...] = ACTION_SIZE
    prompt_size: int = PROMPT_SIZE
    use_prompt: bool = USE_PROMPT
    use_rtc: bool = False
    actual_action_size: tuple[int, ...] = ACTION_SIZE
    actual_times_size: tuple[int, ...] = (32,)
    use_qfae_latents: bool = False
    qfae_latents_size: tuple[int, ...] = (QFAE_NUM_LATENTS, QFAE_LATENT_DIM)
    # Sender mode: output qfae_latents back to client (A 侧编码后回传)
    output_qfae_latents: bool = False
    # Base displacement: 4D raw meters [self_dx, self_dy, peer_dx, peer_dy]
    use_base_displacement: bool = False


class QfaeLatentUseLimiter:
    """Allow each monotonically identified latent into at most N inferences."""

    def __init__(self, max_uses: int) -> None:
        if max_uses < 1:
            raise ValueError(f"qfae_max_uses must be >= 1, got {max_uses}")
        self.max_uses = max_uses
        self.last_generation: int | None = None
        self.use_count = 0

    def reset(self) -> None:
        self.last_generation = None
        self.use_count = 0

    def decide(self, generation: int | None) -> tuple[bool, str, int]:
        """Return (should_use, status, use_index) for one real inference."""
        if generation is None:
            return False, "missing", 0

        generation = int(generation)
        if self.last_generation is not None and generation < self.last_generation:
            # A newer latent has already been observed. Never regress to an older
            # value, even if a buggy/reconnected client delivers it later.
            return False, "skip_regressed_generation", 0

        if self.last_generation is None or generation > self.last_generation:
            self.last_generation = generation
            self.use_count = 0

        if self.use_count >= self.max_uses:
            return False, "skip_exhausted", 0

        self.use_count += 1
        status = "used_new" if self.use_count == 1 else "used_reuse"
        return True, status, self.use_count


def _append_chassis_from_state(actions: np.ndarray, state: np.ndarray) -> np.ndarray:
    """Return actions in the 34-dim executor layout by preserving observed chassis."""
    actions = np.asarray(actions)
    action_dim = actions.shape[-1]
    if action_dim == FULL_ACTION_DIM:
        return actions
    if action_dim != MODEL_ACTION_DIM:
        raise ValueError(
            f"Expected action dim {MODEL_ACTION_DIM} or {FULL_ACTION_DIM}, got {action_dim}"
        )

    flat_state = np.asarray(state).reshape(-1)
    if flat_state.shape[0] < FULL_ACTION_DIM:
        raise ValueError(
            f"Expected state dim at least {FULL_ACTION_DIM}, got {flat_state.shape[0]}"
        )

    chassis = np.broadcast_to(
        flat_state[MODEL_ACTION_DIM:FULL_ACTION_DIM].astype(actions.dtype, copy=False),
        actions.shape[:-1] + (FULL_ACTION_DIM - MODEL_ACTION_DIM,),
    )
    return np.concatenate([actions, chassis], axis=-1)


def _expand_actions_to_full_layout(
    actions: np.ndarray,
    state: np.ndarray,
    action_valid_dim: dict[str, tuple[int, int]] | None = None,
) -> np.ndarray:
    """Expand packed processor actions into the 34-dim executor layout."""
    actions = np.asarray(actions)
    action_dim = actions.shape[-1]
    if action_dim == FULL_ACTION_DIM:
        return actions

    if action_valid_dim is None:
        return _append_chassis_from_state(actions, state)

    ranges = list(action_valid_dim.values())
    packed_dim = sum(max(0, end - start) for start, end in ranges)
    if action_dim != packed_dim:
        return _append_chassis_from_state(actions, state)

    flat_state = np.asarray(state).reshape(-1)
    if flat_state.shape[0] < FULL_ACTION_DIM:
        raise ValueError(
            f"Expected state dim at least {FULL_ACTION_DIM}, got {flat_state.shape[0]}"
        )

    output = np.broadcast_to(
        flat_state[:FULL_ACTION_DIM].astype(actions.dtype, copy=False),
        actions.shape[:-1] + (FULL_ACTION_DIM,),
    ).copy()
    offset = 0
    for start, end in ranges:
        segment_len = end - start
        output[..., start:end] = actions[..., offset:offset + segment_len]
        offset += segment_len
    return output


class SharedDataBuffer:
    """Shared-memory buffer used to exchange numpy arrays between processes."""

    def __init__(self, data_shape: tuple[int, ...], dtype: np.dtype) -> None:
        self.data_shape = data_shape
        self.dtype = dtype
        self.size = int(np.prod(data_shape)) * np.dtype(dtype).itemsize
        self.shm = SharedMemory(create=True, size=self.size)
        self.buffer = np.ndarray(data_shape, dtype=dtype, buffer=self.shm.buf)

    def write(self, data: np.ndarray | float | int) -> None:
        """Write data into the shared buffer."""
        np.copyto(self.buffer, data)

    def read(self) -> np.ndarray:
        """Read a copy of the shared buffer to avoid external mutation."""
        return self.buffer.copy()

    def close(self) -> None:
        """Release the shared memory block."""
        self.shm.close()
        self.shm.unlink()


@dataclass
class SharedBuffers:
    """Container for all shared memory buffers."""

    head: SharedDataBuffer
    left: SharedDataBuffer
    right: SharedDataBuffer
    state: SharedDataBuffer
    prompt: SharedDataBuffer
    input_timestamp: SharedDataBuffer
    output_timestamp: SharedDataBuffer
    output_frame_id: SharedDataBuffer
    output_action: SharedDataBuffer
    reset_flag: SharedDataBuffer
    actual_action_executed: SharedDataBuffer | None = None
    actual_times_executed: SharedDataBuffer | None = None
    qfae_latents: SharedDataBuffer | None = None
    # Shared memory is zero-initialised, so an all-zero latents buffer is
    # indistinguishable from "the client never sent any". Passing those zeros
    # on as valid would make the model attend to garbage instead of degrading
    # to native pi0.5 -- the exact trap Pi05QfaeProcessor warns about when it
    # pairs zero-fill with a False mask. This flag carries that distinction
    # across the process boundary.
    qfae_latents_valid: SharedDataBuffer | None = None
    qfae_latents_generation: SharedDataBuffer | None = None
    # Base displacement (4D raw meters): [self_dx, self_dy, peer_dx, peer_dy]
    base_displacement: SharedDataBuffer | None = None
    base_displacement_valid: SharedDataBuffer | None = None
    base_displacement_generation: SharedDataBuffer | None = None
    # Sender mode: output qfae_latents (A 侧编码后回传给 client)
    output_qfae_latents: SharedDataBuffer | None = None
    output_qfae_latents_valid: SharedDataBuffer | None = None
    output_qfae_latents_timestamp: SharedDataBuffer | None = None
    output_qfae_latents_generation: SharedDataBuffer | None = None

    @classmethod
    def create(cls, config: BufferConfig) -> SharedBuffers:
        """Create all shared buffers from configuration."""
        buffers = cls(
            head=SharedDataBuffer(config.head_img_size, np.float32),
            left=SharedDataBuffer(config.left_img_size, np.float32),
            right=SharedDataBuffer(config.right_img_size, np.float32),
            state=SharedDataBuffer(config.state_size, np.float64),
            prompt=SharedDataBuffer((config.prompt_size,), np.uint8),
            input_timestamp=SharedDataBuffer((1,), np.float64),
            output_timestamp=SharedDataBuffer((1,), np.float64),
            output_frame_id=SharedDataBuffer((1,), np.uint64),
            output_action=SharedDataBuffer(config.action_size, np.float64),
            reset_flag=SharedDataBuffer((1,), np.uint8),
        )
        if config.use_rtc:
            buffers.actual_action_executed = SharedDataBuffer(config.actual_action_size, np.float64)
            buffers.actual_times_executed = SharedDataBuffer(config.actual_times_size, np.float64)
        # Receiver mode: input qfae_latents (B 侧接收 A 发来的 latents)
        if config.use_qfae_latents:
            buffers.qfae_latents = SharedDataBuffer(config.qfae_latents_size, np.float32)
            buffers.qfae_latents_valid = SharedDataBuffer((1,), np.uint8)
            buffers.qfae_latents_generation = SharedDataBuffer((1,), np.uint64)
        # Base displacement (4D raw meters from client)
        if config.use_base_displacement:
            buffers.base_displacement = SharedDataBuffer((4,), np.float32)
            buffers.base_displacement_valid = SharedDataBuffer((1,), np.uint8)
            buffers.base_displacement_generation = SharedDataBuffer((1,), np.uint64)
        # Sender mode: output qfae_latents (A 侧编码后回传给 client)
        if config.output_qfae_latents:
            buffers.output_qfae_latents = SharedDataBuffer(config.qfae_latents_size, np.float32)
            buffers.output_qfae_latents_valid = SharedDataBuffer((1,), np.uint8)
            buffers.output_qfae_latents_timestamp = SharedDataBuffer((1,), np.float64)
            buffers.output_qfae_latents_generation = SharedDataBuffer((1,), np.uint64)
        return buffers

    def close(self) -> None:
        """Close all shared buffers."""
        for buffer in [
            self.head,
            self.left,
            self.right,
            self.state,
            self.prompt,
            self.input_timestamp,
            self.output_timestamp,
            self.output_frame_id,
            self.output_action,
            self.reset_flag,
        ]:
            buffer.close()
        if self.actual_action_executed is not None:
            self.actual_action_executed.close()
        if self.actual_times_executed is not None:
            self.actual_times_executed.close()
        if self.qfae_latents is not None:
            self.qfae_latents.close()
        if self.qfae_latents_valid is not None:
            self.qfae_latents_valid.close()
        if self.qfae_latents_generation is not None:
            self.qfae_latents_generation.close()
        if self.base_displacement is not None:
            self.base_displacement.close()
        if self.base_displacement_valid is not None:
            self.base_displacement_valid.close()
        if self.base_displacement_generation is not None:
            self.base_displacement_generation.close()
        if self.output_qfae_latents is not None:
            self.output_qfae_latents.close()
        if self.output_qfae_latents_valid is not None:
            self.output_qfae_latents_valid.close()
        if self.output_qfae_latents_timestamp is not None:
            self.output_qfae_latents_timestamp.close()
        if self.output_qfae_latents_generation is not None:
            self.output_qfae_latents_generation.close()


class SubAndPubWorker(mp.Process):
    """Background process handling WebSocket I/O."""

    def __init__(
        self,
        host: str,
        port: int,
        buffers: SharedBuffers,
        use_prompt: bool = True,
        prompt_size: int = PROMPT_SIZE,
    ) -> None:
        super().__init__()
        self._host = host
        self._port = port
        self._buffers = buffers
        self._use_prompt = use_prompt
        self._prompt_size = prompt_size

        self._clients: set = set()
        self._sender_clients: set = set()
        self._receiver_clients: set = set()
        self._latent_receiver_clients: set = set()

    def run(self) -> None:
        """Entry point for the subprocess."""
        asyncio.run(self._run_forever())

    async def _run_forever(self) -> None:
        """Start server and run indefinitely."""
        asyncio.create_task(self._broadcast_actions())
        asyncio.create_task(self._broadcast_latents())
        server = await websockets.serve(
            self._handle_connection,
            self._host,
            self._port,
            compression=None,
            max_size=100 * 1024 * 1024,
            max_queue=10,
        )
        module_logger.info(
            "WebSocket I/O worker started on %s:%s", self._host, self._port
        )
        await server.wait_closed()

    def _read_output_snapshot(self, last_frame_id: int) -> dict[str, Any] | None:
        """Read one completely committed inference result."""

        with _mp_lock:
            frame_id = int(self._buffers.output_frame_id.read()[0])
            if frame_id == last_frame_id:
                return None

            response = {
                "frame_id": frame_id,
                "obs_timestamp": float(self._buffers.output_timestamp.read()[0]),
                "actions": self._buffers.output_action.read(),
            }

            return response

    async def _broadcast_actions(self) -> None:
        """Read committed inference results and broadcast them to receivers."""
        last_frame_id = 0
        while True:
            response = self._read_output_snapshot(last_frame_id)
            if response is not None:
                packed_response = msgpack_numpy.packb(response)

                for receiver in list(self._receiver_clients):
                    try:
                        await receiver.send(packed_response)
                    except Exception:
                        continue
                last_frame_id = int(response["frame_id"])

            await asyncio.sleep(0.001)

    def _read_latent_snapshot(self, last_generation: int) -> dict[str, Any] | None:
        """Read one independently committed local-latent result."""
        if self._buffers.output_qfae_latents is None:
            return None
        with _mp_lock:
            generation = int(
                self._buffers.output_qfae_latents_generation.read()[0]
            )
            if generation == last_generation:
                return None
            if not bool(self._buffers.output_qfae_latents_valid.read()[0]):
                return None
            return {
                "type": "qfae_latent",
                "latent_generation": generation,
                "source_obs_timestamp": float(
                    self._buffers.output_qfae_latents_timestamp.read()[0]
                ),
                "qfae_latents": self._buffers.output_qfae_latents.read(),
            }

    async def _broadcast_latents(self) -> None:
        """Broadcast local latents immediately, without waiting for actions."""
        last_generation = 0
        while True:
            response = self._read_latent_snapshot(last_generation)
            if response is not None:
                packed_response = msgpack_numpy.packb(response)
                for receiver in list(self._latent_receiver_clients):
                    try:
                        await receiver.send(packed_response)
                    except Exception:
                        self._latent_receiver_clients.discard(receiver)
                last_generation = int(response["latent_generation"])
            await asyncio.sleep(0.001)

    async def _handle_connection(self, websocket: Any) -> None:
        """Handle a single websocket connection."""
        client_id = id(websocket)
        self._clients.add(websocket)
        module_logger.info("New client connected: %s", client_id)

        try:
            initial_msg = await websocket.recv()
            role_msg = msgpack_numpy.unpackb(initial_msg)
            role = role_msg.get("role")

            if role == "sender":
                await self._handle_sender(websocket, client_id)
            elif role == "receiver":
                await self._handle_receiver(websocket, client_id)
            elif role == "latent_receiver":
                await self._handle_latent_receiver(websocket, client_id)
            else:
                module_logger.warning("Unknown role from client %s: %s", client_id, role)

        except Exception as e:
            module_logger.warning("Error with client %s: %s", client_id, e)

        finally:
            self._clients.discard(websocket)
            self._sender_clients.discard(websocket)
            self._receiver_clients.discard(websocket)
            self._latent_receiver_clients.discard(websocket)

    async def _handle_sender(self, websocket: Any, client_id: int) -> None:
        """Handle sender client that pushes observations."""
        self._sender_clients.add(websocket)
        module_logger.info("Client %s registered as sender", client_id)

        # New sender connection indicates new trajectory, set reset flag
        with _mp_lock:
            self._buffers.reset_flag.write(np.array([1], dtype=np.uint8))
            if self._buffers.qfae_latents_valid is not None:
                self._buffers.qfae_latents_valid.write(np.array([0], dtype=np.uint8))
        module_logger.info("Reset flag set for new trajectory")

        while True:
            try:
                obs_recv = await websocket.recv()
                obs = msgpack_numpy.unpackb(obs_recv)

                # Handle reset control message from client
                if isinstance(obs, dict) and obs.get("reset") == 1:
                    with _mp_lock:
                        self._buffers.reset_flag.write(np.array([1], dtype=np.uint8))
                        if self._buffers.qfae_latents_valid is not None:
                            self._buffers.qfae_latents_valid.write(np.array([0], dtype=np.uint8))
                    module_logger.info("Reset flag set via client message")
                    continue

                self._write_observation_to_buffers(obs)
            except websockets.ConnectionClosed:
                module_logger.info("Sender %s disconnected", client_id)
                break
            except Exception as e:
                module_logger.warning("Error with sender %s: %s", client_id, e)
                await asyncio.sleep(0.005)

    async def _handle_receiver(self, websocket: Any, client_id: int) -> None:
        """Handle receiver client that receives actions."""
        self._receiver_clients.add(websocket)
        module_logger.info("Client %s registered as receiver", client_id)

        while True:
            try:
                await asyncio.sleep(0.1)
            except websockets.ConnectionClosed:
                module_logger.info("Receiver %s disconnected", client_id)
                break

    async def _handle_latent_receiver(self, websocket: Any, client_id: int) -> None:
        """Handle a client that subscribes only to local QFAE latents."""
        self._latent_receiver_clients.add(websocket)
        module_logger.info("Client %s registered as latent_receiver", client_id)
        await websocket.wait_closed()
        module_logger.info("Latent receiver %s disconnected", client_id)

    def _write_observation_to_buffers(self, obs: dict[str, Any]) -> None:
        """Write observation data to shared memory buffers."""
        # Validate latent payload and generation before writing any observation
        # fields. A malformed latent must not partially commit a new timestamp
        # while leaving the previous latent marked valid.
        incoming = None
        latents = None
        generation = None
        if self._buffers.qfae_latents is not None:
            incoming = obs.get("qfae_latents")
            if incoming is not None:
                latents = np.asarray(incoming, dtype=np.float32)
                expected = self._buffers.qfae_latents.data_shape
                if latents.shape != expected:
                    raise ValueError(
                        f"qfae_latents shape {latents.shape} does not match server "
                        f"buffer {expected}. The client must send exactly "
                        f"{expected[0]} x {expected[1]} float32 latents."
                    )
                raw_generation = obs.get("qfae_latents_generation")
                if not isinstance(raw_generation, (int, np.integer)):
                    raise ValueError(
                        "qfae_latents_generation must be an integer whenever "
                        "qfae_latents is present"
                    )
                generation = int(raw_generation)
                if generation < 1 or generation > np.iinfo(np.uint64).max:
                    raise ValueError(f"Invalid qfae_latents_generation: {generation}")

        # Validate base_displacement before committing timestamp
        disp_incoming = None
        disp_array = None
        disp_generation = None
        if self._buffers.base_displacement is not None:
            disp_incoming = obs.get("base_displacement")
            if disp_incoming is not None:
                disp_array = np.asarray(disp_incoming, dtype=np.float32)
                if disp_array.shape != (4,):
                    raise ValueError(
                        f"base_displacement shape {disp_array.shape} != (4,). "
                        "Client must send [self_dx, self_dy, peer_dx, peer_dy] in meters."
                    )
                if not np.all(np.isfinite(disp_array)):
                    raise ValueError(f"base_displacement contains non-finite values: {disp_array}")
                raw_disp_gen = obs.get("base_displacement_generation")
                if not isinstance(raw_disp_gen, (int, np.integer)):
                    raise ValueError(
                        "base_displacement_generation must be an integer whenever "
                        "base_displacement is present"
                    )
                disp_generation = int(raw_disp_gen)
                if disp_generation < 1 or disp_generation > np.iinfo(np.uint64).max:
                    raise ValueError(f"Invalid base_displacement_generation: {disp_generation}")

        with _mp_lock:
            self._buffers.state.write(np.array(obs["state"], dtype=np.float64))
            self._buffers.head.write(
                np.array(obs["images"]["cam_high"], dtype=np.float32)
            )
            self._buffers.left.write(
                np.array(obs["images"]["cam_left_wrist"], dtype=np.float32)
            )
            self._buffers.right.write(
                np.array(obs["images"]["cam_right_wrist"], dtype=np.float32)
            )
            self._buffers.input_timestamp.write(obs["obs_timestamp"])

            if self._use_prompt:
                prompt_str = obs["prompt"]
                prompt_bytes = prompt_str.encode("utf-8")[: self._prompt_size - 1]
                prompt_arr = np.zeros(self._prompt_size, dtype=np.uint8)
                prompt_arr[: len(prompt_bytes)] = np.frombuffer(
                    prompt_bytes, dtype=np.uint8
                )
                prompt_arr[len(prompt_bytes)] = 0
                self._buffers.prompt.write(prompt_arr)

            if self._buffers.actual_action_executed is not None and "actual_action_executed" in obs:
                self._buffers.actual_action_executed.write(
                    np.array(obs["actual_action_executed"], dtype=np.float64)
                )
            if self._buffers.actual_times_executed is not None and "actual_times_executed" in obs:
                self._buffers.actual_times_executed.write(
                    np.array(obs["actual_times_executed"], dtype=np.float64)
                )

            if self._buffers.qfae_latents is not None:
                if incoming is not None:
                    self._buffers.qfae_latents.write(latents)
                    self._buffers.qfae_latents_generation.write(
                        np.array([generation], dtype=np.uint64)
                    )
                # clientB normally repeats its cache on every observation. A
                # missing value is therefore an explicit reset/degrade signal.
                self._buffers.qfae_latents_valid.write(
                    np.array([1 if incoming is not None else 0], dtype=np.uint8)
                )

            if self._buffers.base_displacement is not None:
                if disp_incoming is not None:
                    self._buffers.base_displacement.write(disp_array)
                    self._buffers.base_displacement_generation.write(
                        np.array([disp_generation], dtype=np.uint64)
                    )
                # 未带位移时不调用动作模型（只编码本机latent给对端）
                self._buffers.base_displacement_valid.write(
                    np.array([1 if disp_incoming is not None else 0], dtype=np.uint8)
                )


class WebsocketPolicyServerAsynchronous:
    """Run inference in the main process and communicate via shared memory."""

    def __init__(
        self,
        policy: BasePolicy,
        host: str = "0.0.0.0",
        port: int = 8000,
        buffer_config: BufferConfig | None = None,
        use_rtc: bool = False,
        use_qfae_latents: bool = False,
        output_qfae_latents: bool = False,
        visual_encoder: Any | None = None,
        qfae_max_uses: int = 2,
        qfae_stats_every: int = 100,
        qfae_log_each_inference: bool = True,
        base_disp_max_uses: int = 10,
    ) -> None:
        if qfae_stats_every < 0:
            raise ValueError("qfae_stats_every must be >= 0")
        self._policy = policy
        self._config = buffer_config or BufferConfig()
        self._config.use_rtc = use_rtc
        self._config.use_qfae_latents = use_qfae_latents
        self._visual_encoder = visual_encoder
        self._config.output_qfae_latents = bool(
            output_qfae_latents or visual_encoder is not None
        )
        # 位移功能以 checkpoint 的 processor 配置为准；旧 checkpoint 无此字段，保持关闭
        processor = getattr(policy, "_processor", None)
        self._config.use_base_displacement = bool(
            getattr(processor, "base_displacement_enabled", False)
        )
        self._buffers = SharedBuffers.create(self._config)
        self._output_frame_id = 0
        self._latent_generation = 0
        self._qfae_limiter = QfaeLatentUseLimiter(qfae_max_uses)
        self._qfae_stats_every = qfae_stats_every
        self._qfae_log_each_inference = qfae_log_each_inference
        self._qfae_total_inferences = 0
        self._qfae_stats = {
            "used_new": 0,
            "used_reuse": 0,
            "missing": 0,
            "skip_exhausted": 0,
            "skip_regressed_generation": 0,
        }
        if use_qfae_latents:
            module_logger.info(
                "QFAE latents relay enabled (input): %s x %s float32, max uses=%s",
                *self._config.qfae_latents_size,
                qfae_max_uses,
            )
        if self._config.output_qfae_latents:
            module_logger.info(
                "QFAE latents relay enabled (output): %s x %s float32 per frame",
                *self._config.qfae_latents_size,
            )

        if self._config.use_base_displacement:
            self._base_disp_limiter = QfaeLatentUseLimiter(base_disp_max_uses)
            self._base_disp_next_wait_log = 0.0
            module_logger.info(
                "Base displacement enabled: input order [self_dx, self_dy, peer_dx, peer_dy] "
                "(raw meters), mean=%s std=%s, max uses=%s. Missing displacement → None (model degrades)",
                processor.base_displacement_stats["mean"],
                processor.base_displacement_stats["std"],
                base_disp_max_uses,
            )
        else:
            module_logger.info("Base displacement disabled (checkpoint config)")

        self._worker = SubAndPubWorker(
            host=host,
            port=port,
            buffers=self._buffers,
            use_prompt=self._config.use_prompt,
            prompt_size=self._config.prompt_size,
        )
        self._worker.start()
        self._encoder_thread = None
        if self._visual_encoder is not None:
            self._encoder_thread = threading.Thread(
                target=self._run_encoder_loop,
                name="qfae-visual-encoder",
                daemon=True,
            )
            self._encoder_thread.start()
        module_logger.info("Inference loop started in main process")

    def serve_forever(self) -> None:
        """Run inference loop indefinitely."""
        self._run_inference_loop()

    def _reset_qfae_tracking(self) -> None:
        self._qfae_limiter.reset()
        self._qfae_total_inferences = 0
        for key in self._qfae_stats:
            self._qfae_stats[key] = 0

    def _record_qfae_result(
        self,
        *,
        generation: int | None,
        status: str,
        use_index: int,
        action_shape: tuple[int, ...],
        infer_ms: float,
    ) -> None:
        self._qfae_total_inferences += 1
        self._qfae_stats[status] += 1
        if self._qfae_log_each_inference:
            module_logger.info(
                "[QFAE] infer=%s generation=%s status=%s use=%s/%s "
                "latent=%s action=%s infer_ms=%.2f",
                self._qfae_total_inferences, generation, status, use_index,
                self._qfae_limiter.max_uses,
                self._config.qfae_latents_size if status.startswith("used_") else None,
                action_shape, infer_ms,
            )
        if self._qfae_stats_every and self._qfae_total_inferences % self._qfae_stats_every == 0:
            with_latent = self._qfae_stats["used_new"] + self._qfae_stats["used_reuse"]
            module_logger.info(
                "[QFAE STATS] total=%s with_latent=%s used_new=%s used_reuse=%s "
                "missing=%s skip_exhausted=%s skip_regressed_generation=%s",
                self._qfae_total_inferences, with_latent, self._qfae_stats["used_new"],
                self._qfae_stats["used_reuse"], self._qfae_stats["missing"],
                self._qfae_stats["skip_exhausted"],
                self._qfae_stats["skip_regressed_generation"],
            )

    def _run_encoder_loop(self) -> None:
        """Continuously encode the newest observation, independently of actions."""
        last_obs_timestamp: float | None = None
        expected = self._config.qfae_latents_size
        while True:
            snapshot = self._read_latest_observation(
                last_obs_timestamp, for_action=False
            )
            if snapshot is None:
                time.sleep(0.001)
                continue
            last_obs_timestamp = snapshot["obs_timestamp"]
            images = {
                "cam_high": snapshot["obs_head"].reshape(
                    self._config.head_img_size
                ),
                "cam_left_wrist": snapshot["obs_left"].reshape(
                    self._config.left_img_size
                ),
                "cam_right_wrist": snapshot["obs_right"].reshape(
                    self._config.right_img_size
                ),
            }
            try:
                latents, gpu_ms = _encode_latest_visual(self._visual_encoder, images, snapshot)
                latents = np.asarray(latents, dtype=np.float32)
                if latents.shape != expected:
                    raise ValueError(
                        f"independent encoder returned {latents.shape}, "
                        f"expected {expected}"
                    )
            except Exception:
                module_logger.exception(
                    "Independent QFAE encoding failed for obs_timestamp=%s; "
                    "action inference is unaffected",
                    snapshot["obs_timestamp"],
                )
                continue

            with _mp_lock:
                self._buffers.output_qfae_latents.write(latents)
                self._buffers.output_qfae_latents_timestamp.write(
                    snapshot["obs_timestamp"]
                )
                self._buffers.output_qfae_latents_valid.write(
                    np.array([1], dtype=np.uint8)
                )
                self._latent_generation += 1
                # Generation is the commit marker and must be written last.
                self._buffers.output_qfae_latents_generation.write(
                    np.array([self._latent_generation], dtype=np.uint64)
                )
            module_logger.info("[LATENT] %.2f ms", gpu_ms)

    def _run_inference_loop(self) -> None:
        """Consume the latest complete observation for action inference."""
        last_obs_timestamp: float | None = None
        while True:
            snapshot = self._read_latest_observation(
                last_obs_timestamp, for_action=True
            )
            if snapshot is None:
                time.sleep(0.001)
                continue
            last_obs_timestamp = snapshot["obs_timestamp"]
            self._process_inference(snapshot)

    def _read_latest_observation(
        self,
        last_timestamp: float | None,
        *,
        for_action: bool,
    ) -> dict[str, Any] | None:
        """Atomically copy the newest single-slot observation.

        Action and latent workers keep independent ``last_timestamp`` cursors,
        so each runs latest-only at its own rate without mixing frame metadata.
        """
        with _mp_lock:
            timestamp = float(self._buffers.input_timestamp.read()[0])
            if timestamp <= 0 or timestamp == last_timestamp:
                return None

            snapshot = {
                "obs_timestamp": timestamp,
                "obs_head": self._buffers.head.read(),
                "obs_left": self._buffers.left.read(),
                "obs_right": self._buffers.right.read(),
            }
            if not for_action:
                if getattr(self._visual_encoder, "requires_prompt", False):
                    snapshot["obs_prompt"] = (
                        self._buffers.prompt.read() if self._config.use_prompt else None
                    )
                return snapshot

            snapshot["obs_state"] = self._buffers.state.read()
            snapshot["obs_prompt"] = (
                self._buffers.prompt.read() if self._config.use_prompt else None
            )
            snapshot["actual_action"] = (
                self._buffers.actual_action_executed.read()
                if self._buffers.actual_action_executed is not None
                else None
            )
            snapshot["actual_times"] = (
                self._buffers.actual_times_executed.read()
                if self._buffers.actual_times_executed is not None
                else None
            )
            snapshot["reset"] = bool(self._buffers.reset_flag.read()[0])
            if snapshot["reset"]:
                self._buffers.reset_flag.write(np.array([0], dtype=np.uint8))

            qfae_latents = None
            qfae_generation = None
            if self._buffers.qfae_latents is not None:
                if bool(self._buffers.qfae_latents_valid.read()[0]):
                    qfae_latents = self._buffers.qfae_latents.read()
                    qfae_generation = int(
                        self._buffers.qfae_latents_generation.read()[0]
                    )
            snapshot["qfae_latents"] = qfae_latents
            snapshot["qfae_generation"] = qfae_generation

            base_displacement = None
            base_disp_generation = None
            if self._buffers.base_displacement is not None:
                if bool(self._buffers.base_displacement_valid.read()[0]):
                    base_displacement = self._buffers.base_displacement.read()
                    base_disp_generation = int(
                        self._buffers.base_displacement_generation.read()[0]
                    )
            snapshot["base_displacement"] = base_displacement
            snapshot["base_disp_generation"] = base_disp_generation
            return snapshot

    def _process_inference(self, snapshot: dict[str, Any]) -> None:
        """Process one atomically copied action observation."""
        t0 = time.perf_counter()
        obs_timestamp = snapshot["obs_timestamp"]
        obs_head = snapshot["obs_head"]
        obs_left = snapshot["obs_left"]
        obs_right = snapshot["obs_right"]
        obs_state = snapshot["obs_state"]
        obs_prompt = snapshot["obs_prompt"]
        actual_action = snapshot["actual_action"]
        actual_times = snapshot["actual_times"]

        if snapshot["reset"]:
            self._policy.reset()
            self._reset_qfae_tracking()
            if self._config.use_base_displacement:
                self._base_disp_limiter.reset()
            module_logger.info("Policy reset for new trajectory")

        qfae_latents = snapshot["qfae_latents"]
        qfae_generation = snapshot["qfae_generation"]
        qfae_status = "missing"
        qfae_use_index = 0
        if self._buffers.qfae_latents is not None:
            should_use, qfae_status, qfae_use_index = self._qfae_limiter.decide(
                qfae_generation
            )
            if not should_use:
                qfae_latents = None

        base_displacement = None
        if self._config.use_base_displacement:
            # 位移缺失或过期时传None（类似latent），不skip推理
            base_disp_raw = snapshot["base_displacement"]
            base_disp_generation = snapshot["base_disp_generation"]
            if base_disp_raw is not None:
                should_use, disp_status, disp_use_index = self._base_disp_limiter.decide(
                    base_disp_generation
                )
                if should_use:
                    base_displacement = base_disp_raw
                    if self._qfae_log_each_inference:
                        module_logger.info(
                            "[BASE_DISP] raw[self_dx,self_dy,peer_dx,peer_dy]=%s generation=%s "
                            "status=%s use=%s/%s",
                            np.round(base_displacement, 4).tolist(), base_disp_generation,
                            disp_status, disp_use_index, self._base_disp_limiter.max_uses,
                        )
                else:
                    # 有数据但过期/用尽，传None给模型
                    if self._qfae_log_each_inference:
                        module_logger.info(
                            "[BASE_DISP] skip stale/exhausted: status=%s generation=%s",
                            disp_status, base_disp_generation,
                        )
            else:
                # 首次等待peer数据时偶尔打印（避免刷屏）
                now = time.perf_counter()
                if now >= self._base_disp_next_wait_log:
                    module_logger.info("[BASE_DISP] waiting for peer displacement")
                    self._base_disp_next_wait_log = now + 2.0

        obs_dict = {
            "state": obs_state.reshape(-1),
            "cam_high": obs_head.reshape(self._config.head_img_size),
            "cam_left_wrist": obs_left.reshape(self._config.left_img_size),
            "cam_right_wrist": obs_right.reshape(self._config.right_img_size),
            "obs_timestamp": obs_timestamp,
        }

        if self._config.use_prompt and obs_prompt is not None:
            prompt_str = (
                bytes(obs_prompt).decode("utf-8", errors="ignore").split("\0")[0]
            )
            obs_dict["prompt"] = prompt_str

        if actual_action is not None:
            obs_dict["actual_action_executed"] = actual_action
        if actual_times is not None:
            obs_dict["actual_times_executed"] = actual_times
        if qfae_latents is not None:
            obs_dict["qfae_latents"] = qfae_latents
        if base_displacement is not None:
            obs_dict["base_displacement"] = base_displacement
        action = self._policy.infer(obs_dict)
        processor = getattr(self._policy, "_processor", None)
        action_valid_dim = getattr(processor, "action_valid_dim", None)
        action["actions"] = _expand_actions_to_full_layout(
            action["actions"], obs_state, action_valid_dim
        )
        infer_ms = (time.perf_counter() - t0) * 1000.0
        module_logger.info("[ACTION] %.2f ms", infer_ms)
        if self._config.use_qfae_latents:
            self._record_qfae_result(
                generation=qfae_generation,
                status=qfae_status,
                use_index=qfae_use_index,
                action_shape=tuple(action["actions"].shape),
                infer_ms=infer_ms,
            )

        # Publish one atomic result snapshot. output_frame_id is written last
        # and acts as the commit marker observed by the broadcaster.
        with _mp_lock:
            self._buffers.output_action.write(action["actions"])

            self._buffers.output_timestamp.write(obs_timestamp)
            self._output_frame_id += 1
            self._buffers.output_frame_id.write(
                np.array([self._output_frame_id], dtype=np.uint64)
            )


def _encode_latest_visual(encoder, images, snapshot):
    """Opt-in language sender dispatch; legacy encoder API is unchanged."""
    if not getattr(encoder, "requires_prompt", False):
        return encoder.encode(images)
    raw = snapshot.get("obs_prompt")
    if raw is None:
        raise ValueError("Language-conditioned sender requires a local observation prompt")
    prompt = bytes(raw).decode("utf-8", errors="strict").split("\0")[0]
    return encoder.encode(images, prompt=prompt)


class DummyPolicy(BasePolicy):
    """Simple policy used for local debugging."""

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Return random actions after a simulated delay."""
        time.sleep(0.042)
        action = np.random.rand(50, 31).astype(np.float64)
        return {"actions": action}


if __name__ == "__main__":
    setup_logging(level="info")
    module_logger.info("Starting server...")
    server = WebsocketPolicyServerAsynchronous(
        policy=DummyPolicy(), host="0.0.0.0", port=8000
    )
    server.serve_forever()
