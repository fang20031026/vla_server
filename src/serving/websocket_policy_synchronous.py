"""Unified WebSocket policy I/O (client + server) in a single module.

Classes:
    WebsocketPolicyServer: Async server exposing Policy over websockets.
    WebsocketClientPolicy: Sync client wrapper implementing BasePolicy.
"""

from __future__ import annotations

import asyncio
import logging
import time
import traceback
from typing import Any

import websockets.asyncio.server
import websockets.frames
import websockets.sync.client
from typing_extensions import override

from src.serving import msgpack_numpy
from src.serving.policy import BasePolicy

module_logger = logging.getLogger(__name__)


class WebsocketPolicyServerSynchronous:
    """Serves a policy using the websocket protocol."""

    def __init__(
        self,
        policy: BasePolicy,
        host: str = "0.0.0.0",
        port: int = 8000,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata or {}
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def serve_forever(self) -> None:
        """Start the server and run forever."""
        asyncio.run(self._run())

    async def _run(self) -> None:
        """Run the websocket server."""
        async with websockets.asyncio.server.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
        ) as server:
            await server.serve_forever()

    async def _handler(
        self, websocket: websockets.asyncio.server.ServerConnection
    ) -> None:
        """Handle a single websocket connection."""
        module_logger.info("Connection from %s opened", websocket.remote_address)
        packer = msgpack_numpy.Packer()

        await websocket.send(packer.pack(self._metadata))

        # Consume the client handshake message (e.g. {"role": "sender"})
        msgpack_numpy.unpackb(await websocket.recv())

        while True:
            try:
                t0 = time.perf_counter()
                obs = msgpack_numpy.unpackb(await websocket.recv())
                # Flatten images dict to top level
                if "images" in obs:
                    obs.update(obs.pop("images"))
                action = self._policy.infer(obs)
                infer_ms = (time.perf_counter() - t0) * 1000.0
                module_logger.info("Inference time: %.2f ms", infer_ms)
                await websocket.send(packer.pack(action))
            except websockets.ConnectionClosed:
                module_logger.info("Connection from %s closed", websocket.remote_address)
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise


class WebsocketClientPolicy(BasePolicy):
    """Implements the Policy interface by communicating with a server over websocket."""

    def __init__(self, host: str = "0.0.0.0", port: int = 8000) -> None:
        self._uri = f"ws://{host}:{port}"
        self._packer = msgpack_numpy.Packer()
        self._ws, self._server_metadata = self._wait_for_server()

    def get_server_metadata(self) -> dict[str, Any]:
        """Return metadata received from the server."""
        return self._server_metadata

    @override
    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Infer actions from observations via websocket."""
        data = self._packer.pack(obs)
        self._ws.send(data)
        response = self._ws.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Error in inference server:\n{response}")
        return msgpack_numpy.unpackb(response)

    @override
    def reset(self) -> None:
        """Reset the policy state."""

    def _wait_for_server(
        self,
    ) -> tuple[websockets.sync.client.ClientConnection, dict[str, Any]]:
        """Wait for the server to become available and return connection + metadata."""
        module_logger.info("Waiting for server at %s...", self._uri)
        while True:
            try:
                conn = websockets.sync.client.connect(
                    self._uri, compression=None, max_size=None
                )
                metadata = msgpack_numpy.unpackb(conn.recv())
                return conn, metadata
            except ConnectionRefusedError:
                module_logger.info("Still waiting for server...")
                time.sleep(5)
