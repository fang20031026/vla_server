"""Serve a trained policy via a WebSocket inference server."""

import dataclasses
import logging
import socket
from dataclasses import field
from typing import Any, Dict

import tyro

from src.serving import websocket_policy
from src.serving.policy import create_trained_policy
from src.serving.websocket_policy_server_asynchronous import WebsocketPolicyServerAsynchronous
from src.utils.logging import setup_logging

@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # Specifies how to load the policy. If not provided, the default policy for the environment will be used.
    checkpoint: str

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
    # prompt.
    default_prompt: str | None = None
    
    # Port to serve the policy on.
    port: int = 8000
    # Record the policy's behavior for debugging.
    record: bool = False

    # Attention implementation.
    attn_implementation: str = "flash_attention_2"

    # Torch dtype.
    torch_dtype: str = "bfloat16" # "bfloat16" or "float32"

    # Optional metadata 
    dataset_name: str = "astribot"

    # Optional cfg beta for Classifier-Free Guidance
    cfg_beta: float = 1.0

    # Number of denoising steps for flow matching inference
    denoise_num_steps: int = 10

    # Server type: "sync" for blocking inference, "async" for smooth inference
    server_type: str = "async"  # "sync" or "async"

def create_policy(args: Args):
    metadata = {}
    metadata["dataset_name"] = args.dataset_name

    """Create a policy from the given arguments."""
    return create_trained_policy(
        args.checkpoint,
        attn_implementation=args.attn_implementation,
        torch_dtype=args.torch_dtype,
        warm_up_model=True,
        cfg_beta=args.cfg_beta,
        denoise_num_steps=args.denoise_num_steps,
        metadata=metadata,
    )

def main(args: Args) -> None:
    policy = create_policy(args)
    policy_metadata = policy.metadata
    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)

    if args.server_type not in ["sync", "async"]:
        raise ValueError(f"Invalid server_type: {args.server_type}. Must be 'sync' or 'async'.")

    logging.info("Creating %s server (host: %s, ip: %s)", args.server_type, hostname, local_ip)

    if args.server_type == "sync":
        # Synchronous (blocking) inference server
        server = websocket_policy.WebsocketPolicyServer(
            policy=policy,
            host="0.0.0.0",
            port=args.port,
            metadata=policy_metadata,
        )
    else:
        # Asynchronous (smooth) inference server
        server = WebsocketPolicyServerAsynchronous(
            policy=policy,
            host="0.0.0.0",
            port=args.port,
        )

    server.serve_forever()

if __name__ == "__main__":
    setup_logging(level="info")
    main(tyro.cli(Args))
