import dataclasses
import logging
import socket
import tyro
from serving import websocket_policy
from serving import policy_factory as _policy_factory
from vla.training.pipeline import get_config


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


def create_policy(args: Args):
    """Create a policy from the given arguments."""
    config_path = args.checkpoint + "/infer_config.json"
    return _policy_factory.create_trained_policy(
        get_config(config_path, infer=True), args.checkpoint, default_prompt=args.default_prompt
    )


def main(args: Args) -> None:
    policy = create_policy(args)
    policy_metadata = policy.metadata
    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    server = websocket_policy.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))