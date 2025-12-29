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
from multiprocessing.shared_memory import SharedMemory
from typing import Any

import numpy as np
import websockets

from . import msgpack_numpy
from .policy import BasePolicy
from src.utils.logging import setup_logging

module_logger = logging.getLogger(__name__)

mp_lock = mp.Lock()

# Assumed observation shapes (channel-first).
HEAD_IMG_SIZE = (3, 224, 224)
LEFT_IMG_SIZE = (3, 224, 224)
RIGHT_IMG_SIZE = (3, 224, 224)
STATE_SIZE = (31,)
ACTION_SIZE = (32, 31)

USE_PROMPT = True
PROMPT_SIZE = 128  # Prompt length in bytes.


class SharedDataBuffer:
    """Shared-memory buffer used to exchange numpy arrays between processes."""

    def __init__(self, data_shape: tuple[int, ...], dtype: np.dtype):
        self.data_shape = data_shape
        self.dtype = dtype
        self.size = int(np.prod(data_shape)) * np.dtype(dtype).itemsize
        
        # Allocate a shared memory block.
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


class SubAndPubWorker(mp.Process):
    def __init__(self, host: str, port: int,
                 input_buffer_head: SharedDataBuffer, input_buffer_left: SharedDataBuffer,
                 input_buffer_right: SharedDataBuffer, input_buffer_state: SharedDataBuffer,
                 input_buffer_prompt: SharedDataBuffer, input_buffer_timestamp: SharedDataBuffer,
                 output_buffer_timestamp: SharedDataBuffer, output_buffer_action: SharedDataBuffer):
        """Initialize the background process handling WebSocket I/O."""
        super().__init__()
        self.clients = set()
        self.sender_clients = set()
        self.receiver_clients = set()
        self._host = host
        self._port = port
        self.input_buffer_head = input_buffer_head
        self.input_buffer_left = input_buffer_left
        self.input_buffer_right = input_buffer_right
        self.input_buffer_state = input_buffer_state
        self.input_buffer_prompt = input_buffer_prompt
        self.input_buffer_timestamp = input_buffer_timestamp
        self.output_buffer_timestamp = output_buffer_timestamp
        self.output_buffer_action = output_buffer_action
    
    def run(self):
        asyncio.run(self.run_self())
    
    async def run_self(self):
        await self.start_self()
        await asyncio.Future()  # run forever
    
    async def start_self(self):
        asyncio.create_task(self._process_messages())
        server = await websockets.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=100 * 1024 * 1024,  # 100MB
            max_queue=10,
        )
        module_logger.info("WebSocket I/O worker started on %s:%s", self._host, self._port)
        return server

    async def _process_messages(self):
        """Read inference results from shared memory and broadcast to receivers."""
        last_timestamp = 0.0
        while True:
            timestamp = self.output_buffer_timestamp.read()
            action = self.output_buffer_action.read()

            if timestamp is not None and action is not None:
                if timestamp[0] != last_timestamp:
                    response = {
                        "obs_timestamp": float(timestamp[0]),
                        "actions": action,
                    }
                    packed_response = msgpack_numpy.packb(response)

                    for receiver in self.receiver_clients:
                        try:
                            await receiver.send(packed_response)
                        except Exception:
                            continue
                    last_timestamp = timestamp[0]
            
            await asyncio.sleep(0.001)

    async def _handler(self, websocket):
        # Assign a unique id for each connection.
        client_id = id(websocket)
        self.clients.add(websocket)
        module_logger.info("New client connected: %s", client_id)

        try:
            # Determine connection role: sender or receiver.
            initial_msg = await websocket.recv()
            role_msg = msgpack_numpy.unpackb(initial_msg)

            if role_msg.get("role") == "sender":
                self.sender_clients.add(websocket)
                module_logger.info("Client %s registered as sender", client_id)
                
                while True:
                    try:
                        obs_recv = await websocket.recv()
                        obs = msgpack_numpy.unpackb(obs_recv)

                        # Write observation to shared memory under lock.
                        with mp_lock:
                            self.input_buffer_state.write(np.array(obs["state"], dtype=np.float64))
                            self.input_buffer_head.write(np.array(obs["images"]["cam_high"], dtype=np.float32))
                            self.input_buffer_left.write(np.array(obs["images"]["cam_left_wrist"], dtype=np.float32))
                            self.input_buffer_right.write(np.array(obs["images"]["cam_right_wrist"], dtype=np.float32))
                            self.input_buffer_timestamp.write(obs["obs_timestamp"])
                            if USE_PROMPT:
                                prompt_str = obs["prompt"]
                                prompt_bytes = prompt_str.encode("utf-8")[: PROMPT_SIZE - 1]
                                prompt_arr = np.zeros(PROMPT_SIZE, dtype=np.uint8)
                                prompt_arr[: len(prompt_bytes)] = np.frombuffer(prompt_bytes, dtype=np.uint8)
                                prompt_arr[len(prompt_bytes)] = 0
                                self.input_buffer_prompt.write(prompt_arr)

                    except websockets.ConnectionClosed:
                        module_logger.info("Sender %s disconnected", client_id)
                        break
                    except Exception as e:
                        module_logger.warning("Error with sender %s: %s", client_id, e)
                        await asyncio.sleep(0.005)
            
            elif role_msg.get("role") == "receiver":
                self.receiver_clients.add(websocket)
                module_logger.info("Client %s registered as receiver", client_id)
                
                while True:
                    await asyncio.sleep(0.1)

        except Exception as e:
            module_logger.warning("Error with client %s: %s", client_id, e)
        
        finally:
            self.clients.discard(websocket)
            self.sender_clients.discard(websocket)
            self.receiver_clients.discard(websocket)


class WebsocketPolicyServerAsynchronous:
    """Run inference in the main process and communicate via shared memory."""

    def __init__(self, policy: BasePolicy, host: str = "0.0.0.0", port: int = 8000) -> None:
        self._policy = policy
        
        # Shared-memory buffers (shapes are channel-first).
        self.input_buffer_head = SharedDataBuffer(HEAD_IMG_SIZE, np.float32)
        self.input_buffer_left = SharedDataBuffer(LEFT_IMG_SIZE, np.float32)
        self.input_buffer_right = SharedDataBuffer(RIGHT_IMG_SIZE, np.float32)
        self.input_buffer_state = SharedDataBuffer(STATE_SIZE, np.float64)
        self.input_buffer_prompt = SharedDataBuffer((PROMPT_SIZE,), np.uint8)
        self.input_buffer_timestamp = SharedDataBuffer((1, ), np.float64)
        self.output_buffer_timestamp = SharedDataBuffer((1, ), np.float64)
        self.output_buffer_action = SharedDataBuffer(ACTION_SIZE, np.float64)

        self.worker = SubAndPubWorker(
            host=host,
            port=port,
            input_buffer_head=self.input_buffer_head,
            input_buffer_left=self.input_buffer_left,
            input_buffer_right=self.input_buffer_right,
            input_buffer_state=self.input_buffer_state,
            input_buffer_prompt=self.input_buffer_prompt,
            input_buffer_timestamp=self.input_buffer_timestamp,
            output_buffer_timestamp=self.output_buffer_timestamp,
            output_buffer_action=self.output_buffer_action
        )
        self.worker.start()
        module_logger.info("Inference loop started in main process")
        self.run_infer()
    
    def run_infer(self):
        last_obs_timestamp = None
        obs_dict = {
            "cam_high": None,
            "cam_left_wrist": None,
            "cam_right_wrist": None,
            "obs_timestamp": None
        }
        while True:
            t0 = time.perf_counter()
            with mp_lock:
                obs_head, obs_left, obs_right, obs_state, obs_timestamp =\
                    self.input_buffer_head.read(), self.input_buffer_left.read(),\
                    self.input_buffer_right.read(), self.input_buffer_state.read(),\
                    self.input_buffer_timestamp.read()
                if USE_PROMPT:
                    obs_prompt = self.input_buffer_prompt.read()

            if any(x is None for x in [obs_head, obs_left, obs_right, obs_timestamp]):
                time.sleep(0.001)
                continue

            if last_obs_timestamp is None:
                last_obs_timestamp = obs_timestamp[0]

            if obs_timestamp[0] != last_obs_timestamp:
                last_obs_timestamp = obs_timestamp[0]
                # obs_dict["obs_timestamp"] = obs_timestamp[0]
                obs_dict["state"] = obs_state.reshape(-1)
                obs_dict["cam_high"] = obs_head.reshape(HEAD_IMG_SIZE)
                obs_dict["cam_left_wrist"] = obs_left.reshape(LEFT_IMG_SIZE)
                obs_dict["cam_right_wrist"] = obs_right.reshape(RIGHT_IMG_SIZE)

                if USE_PROMPT:
                    prompt_str = bytes(obs_prompt).decode("utf-8", errors="ignore").split("\0")[0]
                    obs_dict["prompt"] = prompt_str

                action = self._policy.infer(obs_dict)
                t1 = time.perf_counter()
                infer_ms = (t1 - t0) * 1000.0
                module_logger.debug("Inference time: %.2f ms", infer_ms)

                self.output_buffer_timestamp.write(obs_timestamp[0])
                self.output_buffer_action.write(action["actions"])
            else:
                time.sleep(0.001)

class DummyPolicy(BasePolicy):
    """Simple policy used for local debugging."""

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        time.sleep(0.042)
        action = np.random.rand(50, 31).astype(np.float64)
        return {"actions": action}


if __name__ == "__main__":
    setup_logging(level="info")
    module_logger.info("Starting server...")
    server = WebsocketPolicyServerAsynchronous(policy=DummyPolicy(), host="0.0.0.0", port=8000)
