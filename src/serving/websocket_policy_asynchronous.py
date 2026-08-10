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
# Must match the checkpoint's qfae_num_latents / qfae_latent_dim.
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
    # Sender mode: output qfae_latents (A 侧编码后回传给 client)
    output_qfae_latents: SharedDataBuffer | None = None
    output_qfae_latents_valid: SharedDataBuffer | None = None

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
        # Sender mode: output qfae_latents (A 侧编码后回传给 client)
        if config.output_qfae_latents:
            buffers.output_qfae_latents = SharedDataBuffer(config.qfae_latents_size, np.float32)
            buffers.output_qfae_latents_valid = SharedDataBuffer((1,), np.uint8)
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
        if self.output_qfae_latents is not None:
            self.output_qfae_latents.close()
        if self.output_qfae_latents_valid is not None:
            self.output_qfae_latents_valid.close()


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

    def run(self) -> None:
        """Entry point for the subprocess."""
        asyncio.run(self._run_forever())

    async def _run_forever(self) -> None:
        """Start server and run indefinitely."""
        asyncio.create_task(self._broadcast_actions())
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

    async def _broadcast_actions(self) -> None:
        """Read inference results from shared memory and broadcast to receivers."""
        last_timestamp = 0.0
        while True:
            timestamp = self._buffers.output_timestamp.read()
            action = self._buffers.output_action.read()

            if timestamp[0] != last_timestamp:
                response = {
                    "obs_timestamp": float(timestamp[0]),
                    "actions": action,
                }

                # Sender mode: include output_qfae_latents if available
                if self._buffers.output_qfae_latents is not None:
                    if bool(self._buffers.output_qfae_latents_valid.read()[0]):
                        latents = self._buffers.output_qfae_latents.read()
                        response["qfae_latents"] = latents
                    else:
                        response["qfae_latents"] = None

                packed_response = msgpack_numpy.packb(response)

                for receiver in list(self._receiver_clients):
                    try:
                        await receiver.send(packed_response)
                    except Exception:
                        continue
                last_timestamp = timestamp[0]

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
            else:
                module_logger.warning("Unknown role from client %s: %s", client_id, role)

        except Exception as e:
            module_logger.warning("Error with client %s: %s", client_id, e)

        finally:
            self._clients.discard(websocket)
            self._sender_clients.discard(websocket)
            self._receiver_clients.discard(websocket)

    async def _handle_sender(self, websocket: Any, client_id: int) -> None:
        """Handle sender client that pushes observations."""
        self._sender_clients.add(websocket)
        module_logger.info("Client %s registered as sender", client_id)

        # New sender connection indicates new trajectory, set reset flag
        with _mp_lock:
            self._buffers.reset_flag.write(np.array([1], dtype=np.uint8))
        module_logger.info("Reset flag set for new trajectory")

        while True:
            try:
                obs_recv = await websocket.recv()
                obs = msgpack_numpy.unpackb(obs_recv)

                # Handle reset control message from client
                if isinstance(obs, dict) and obs.get("reset") == 1:
                    with _mp_lock:
                        self._buffers.reset_flag.write(np.array([1], dtype=np.uint8))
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

    def _write_observation_to_buffers(self, obs: dict[str, Any]) -> None:
        """Write observation data to shared memory buffers."""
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
                incoming = obs.get("qfae_latents")
                if incoming is not None:
                    latents = np.asarray(incoming, dtype=np.float32)
                    expected = self._buffers.qfae_latents.data_shape
                    # The buffer is fixed-size, so np.copyto would raise on a
                    # mismatch anyway. Check first to name the actual problem:
                    # a client sending a token count the server was not sized for.
                    if latents.shape != expected:
                        raise ValueError(
                            f"qfae_latents shape {latents.shape} does not match server "
                            f"buffer {expected}. The client must send exactly "
                            f"{expected[0]} x {expected[1]} float32 latents."
                        )
                    self._buffers.qfae_latents.write(latents)
                # Written on both branches: a client that stops sending latents
                # mid-run must not leave the previous frame's latents marked
                # valid, or inference would silently reuse a stale external view.
                self._buffers.qfae_latents_valid.write(
                    np.array([1 if incoming is not None else 0], dtype=np.uint8)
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
    ) -> None:
        self._policy = policy
        self._config = buffer_config or BufferConfig()
        self._config.use_rtc = use_rtc
        self._config.use_qfae_latents = use_qfae_latents
        self._config.output_qfae_latents = output_qfae_latents
        self._buffers = SharedBuffers.create(self._config)
        if use_qfae_latents:
            module_logger.info(
                "QFAE latents relay enabled (input): %s x %s float32 per frame",
                *self._config.qfae_latents_size,
            )
        if output_qfae_latents:
            module_logger.info(
                "QFAE latents relay enabled (output): %s x %s float32 per frame",
                *self._config.qfae_latents_size,
            )

        self._worker = SubAndPubWorker(
            host=host,
            port=port,
            buffers=self._buffers,
            use_prompt=self._config.use_prompt,
            prompt_size=self._config.prompt_size,
        )
        self._worker.start()
        module_logger.info("Inference loop started in main process")

    def serve_forever(self) -> None:
        """Run inference loop indefinitely."""
        self._run_inference_loop()

    def _run_inference_loop(self) -> None:
        """Main inference loop reading from shared memory."""
        last_obs_timestamp: float | None = None

        while True:
            obs_timestamp = self._read_input_buffers()
            if obs_timestamp is None:
                time.sleep(0.001)
                continue

            if last_obs_timestamp is None:
                last_obs_timestamp = obs_timestamp

            if obs_timestamp != last_obs_timestamp:
                last_obs_timestamp = obs_timestamp
                self._process_inference(obs_timestamp)
            else:
                time.sleep(0.001)

    def _read_input_buffers(self) -> float | None:
        """Read observation data from shared memory buffers."""
        with _mp_lock:
            timestamp = self._buffers.input_timestamp.read()
        return timestamp[0] if timestamp is not None else None

    def _process_inference(self, obs_timestamp: float) -> None:
        """Process a single inference step."""
        t0 = time.perf_counter()

        with _mp_lock:
            # Check and clear reset flag for new trajectory
            reset_flag = self._buffers.reset_flag.read()[0]
            if reset_flag:
                self._buffers.reset_flag.write(np.array([0], dtype=np.uint8))
                self._policy.reset()
                module_logger.info("Policy reset for new trajectory")

            obs_head = self._buffers.head.read()
            obs_left = self._buffers.left.read()
            obs_right = self._buffers.right.read()
            obs_state = self._buffers.state.read()
            obs_prompt = (
                self._buffers.prompt.read() if self._config.use_prompt else None
            )
            actual_action = (
                self._buffers.actual_action_executed.read()
                if self._buffers.actual_action_executed is not None
                else None
            )
            actual_times = (
                self._buffers.actual_times_executed.read()
                if self._buffers.actual_times_executed is not None
                else None
            )
            qfae_latents = None
            if self._buffers.qfae_latents is not None:
                if bool(self._buffers.qfae_latents_valid.read()[0]):
                    qfae_latents = self._buffers.qfae_latents.read()

        obs_dict = {
            "state": obs_state.reshape(-1)[:MODEL_ACTION_DIM],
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
        # Absent (not zero-filled) when the client sent none, so the model
        # degrades to native pi0.5 rather than attending to a blank view.
        if qfae_latents is not None:
            obs_dict["qfae_latents"] = qfae_latents

        action = self._policy.infer(obs_dict)
        action["actions"] = _append_chassis_from_state(action["actions"], obs_state)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        module_logger.debug("Inference time: %.2f ms", infer_ms)

        self._buffers.output_timestamp.write(obs_timestamp)
        self._buffers.output_action.write(action["actions"])

        # Sender mode: write output qfae_latents to shared memory
        if self._buffers.output_qfae_latents is not None:
            latents = action.get("qfae_latents")
            if latents is not None:
                if isinstance(latents, np.ndarray):
                    self._buffers.output_qfae_latents.write(latents.astype(np.float32))
                    self._buffers.output_qfae_latents_valid.write(np.array([1], dtype=np.uint8))
                else:
                    # latents 为 None（encoder 失败）
                    self._buffers.output_qfae_latents_valid.write(np.array([0], dtype=np.uint8))
            else:
                # policy 没返回 qfae_latents（不是 sender 模式）
                self._buffers.output_qfae_latents_valid.write(np.array([0], dtype=np.uint8))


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
