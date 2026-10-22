import numpy as np
import importlib.util
import sys
import types
from pathlib import Path


def _load_policy_module():
    peft_module = types.ModuleType("peft")
    peft_module.PeftModel = object

    transformers_module = types.ModuleType("transformers")
    transformers_module.AutoModel = object
    transformers_module.AutoProcessor = object

    src_pkg = types.ModuleType("src")
    src_pkg.__path__ = []
    models_module = types.ModuleType("src.models")
    models_module.ensure_model_registered = lambda *args, **kwargs: None

    sys.modules["peft"] = peft_module
    sys.modules["transformers"] = transformers_module
    sys.modules["src"] = src_pkg
    sys.modules["src.models"] = models_module

    module_path = Path(__file__).resolve().parents[1] / "src" / "serving" / "policy.py"
    spec = importlib.util.spec_from_file_location("_policy_under_test", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_select_state_for_chassis_action_layout_skips_head_dims():
    module = _load_policy_module()
    state = np.arange(34, dtype=np.float64)
    action_valid_dim = {
        "torso": (0, 9),
        "left_arm": (9, 18),
        "left_gripper": (18, 19),
        "right_arm": (19, 28),
        "right_gripper": (28, 29),
        "chassis": (31, 34),
    }

    compact_state = module.select_state_for_action_layout(state, action_valid_dim)

    assert compact_state.shape == (32,)
    np.testing.assert_array_equal(compact_state[:29], state[:29])
    np.testing.assert_array_equal(compact_state[29:32], state[31:34])


def test_restore_compact_chassis_actions_to_full_state_layout():
    module = _load_policy_module()
    state = np.arange(34, dtype=np.float64)
    compact_actions = np.arange(32 * 32, dtype=np.float64).reshape(32, 32)
    action_valid_dim = {
        "torso": (0, 9),
        "left_arm": (9, 18),
        "left_gripper": (18, 19),
        "right_arm": (19, 28),
        "right_gripper": (28, 29),
        "chassis": (31, 34),
    }

    full_actions = module.restore_actions_to_state_layout(
        compact_actions, state, action_valid_dim
    )

    assert full_actions.shape == (32, 34)
    np.testing.assert_array_equal(full_actions[:, :29], compact_actions[:, :29])
    np.testing.assert_array_equal(full_actions[:, 29:31], np.tile(state[29:31], (32, 1)))
    np.testing.assert_array_equal(full_actions[:, 31:34], compact_actions[:, 29:32])
