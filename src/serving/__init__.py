"""Serving

Inference serving infrastructure for trained robot learning models.

Classes:
    BasePolicy: Abstract base class for policy implementations.
    Policy: Main policy wrapper for model inference.
    WebsocketPolicyServerSynchronous: Synchronous WebSocket server for real-time inference.
    WebsocketPolicyServerAsynchronous: Asynchronous WebSocket server for real-time inference.
    WebsocketClientPolicy: Client for connecting to WebSocket policy server.

Functions:
    create_trained_policy: Factory function to create policy from checkpoint.
"""

from .policy import BasePolicy, Policy, create_trained_policy
from .websocket_policy_synchronous import WebsocketPolicyServerSynchronous, WebsocketClientPolicy
from .websocket_policy_asynchronous import WebsocketPolicyServerAsynchronous
from . import msgpack_numpy

# Alias for backward compatibility
WebsocketPolicyServer = WebsocketPolicyServerSynchronous

__all__ = [
    "BasePolicy",
    "Policy",
    "create_trained_policy",
    "WebsocketPolicyServer",
    "WebsocketPolicyServerSynchronous",
    "WebsocketPolicyServerAsynchronous",
    "WebsocketClientPolicy",
    "msgpack_numpy",
]
