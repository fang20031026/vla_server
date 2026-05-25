import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest


def _load_async_server_module():
    src_pkg = types.ModuleType("src")
    src_pkg.__path__ = []
    serving_pkg = types.ModuleType("src.serving")
    serving_pkg.__path__ = []
    msgpack_numpy = types.ModuleType("src.serving.msgpack_numpy")
    msgpack_numpy.packb = lambda value: value
    msgpack_numpy.unpackb = lambda value: value

    policy_module = types.ModuleType("src.serving.policy")

    class BasePolicy:
        pass

    policy_module.BasePolicy = BasePolicy

    utils_pkg = types.ModuleType("src.utils")
    utils_pkg.__path__ = []
    logging_module = types.ModuleType("src.utils.logging")
    logging_module.setup_logging = lambda *args, **kwargs: None
    websockets_module = types.ModuleType("websockets")
    websockets_module.serve = lambda *args, **kwargs: None
    websockets_module.ConnectionClosed = RuntimeError

    sys.modules["src"] = src_pkg
    sys.modules["src.serving"] = serving_pkg
    sys.modules["src.serving.msgpack_numpy"] = msgpack_numpy
    sys.modules["src.serving.policy"] = policy_module
    sys.modules["src.utils"] = utils_pkg
    sys.modules["src.utils.logging"] = logging_module
    sys.modules["websockets"] = websockets_module

    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "serving"
        / "websocket_policy_asynchronous.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_websocket_policy_asynchronous_under_test", module_path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_append_chassis_from_state_expands_31_dim_actions_to_34_dim():
    module = _load_async_server_module()
    actions = np.arange(32 * 31, dtype=np.float64).reshape(32, 31)
    state = np.arange(34, dtype=np.float64)

    expanded = module._append_chassis_from_state(actions, state)

    assert expanded.shape == (32, 34)
    np.testing.assert_array_equal(expanded[:, :31], actions)
    np.testing.assert_array_equal(expanded[:, 31:], np.tile(state[31:34], (32, 1)))


def test_append_chassis_from_state_leaves_34_dim_actions_unchanged():
    module = _load_async_server_module()
    actions = np.arange(32 * 34, dtype=np.float64).reshape(32, 34)
    state = np.arange(34, dtype=np.float64)

    expanded = module._append_chassis_from_state(actions, state)

    np.testing.assert_array_equal(expanded, actions)


def test_append_chassis_from_state_rejects_unexpected_action_dim():
    module = _load_async_server_module()
    actions = np.arange(32 * 30, dtype=np.float64).reshape(32, 30)
    state = np.arange(34, dtype=np.float64)

    with pytest.raises(ValueError, match="Expected action dim 31 or 34"):
        module._append_chassis_from_state(actions, state)
