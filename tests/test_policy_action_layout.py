import importlib.util
import sys
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest


_POLICY_MODULE = None


def _load_policy_module():
    global _POLICY_MODULE
    if _POLICY_MODULE is not None:
        return _POLICY_MODULE
    peft_module = types.ModuleType("peft")

    class PeftModel:
        pass

    peft_module.PeftModel = PeftModel

    transformers_module = types.ModuleType("transformers")

    class AutoModel:
        pass

    class AutoProcessor:
        pass

    transformers_module.AutoModel = AutoModel
    transformers_module.AutoProcessor = AutoProcessor

    models_module = types.ModuleType("src.models")
    models_module.ensure_model_registered = lambda *args, **kwargs: None

    module_path = (
        Path(__file__).resolve().parents[1] / "src" / "serving" / "policy.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_policy_action_layout_under_test", module_path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    with mock.patch.dict(
        sys.modules,
        {
            "peft": peft_module,
            "transformers": transformers_module,
            "src.models": models_module,
        },
    ):
        spec.loader.exec_module(module)
    _POLICY_MODULE = module
    return _POLICY_MODULE


CHASSIS_WITHOUT_HEAD_LAYOUT = {
    "torso": (0, 9),
    "left_arm": (9, 18),
    "left_gripper": (18, 19),
    "right_arm": (19, 28),
    "right_gripper": (28, 29),
    "chassis": (31, 34),
}


def test_restore_compact_actions_places_chassis_after_preserved_head():
    module = _load_policy_module()
    actions = np.arange(2 * 32, dtype=np.float32).reshape(2, 32)
    state = np.arange(34, dtype=np.float64) + 1000

    restored = module.restore_actions_to_state_layout(
        actions, state, CHASSIS_WITHOUT_HEAD_LAYOUT
    )

    assert restored.shape == (2, 34)
    np.testing.assert_array_equal(restored[:, :29], actions[:, :29])
    np.testing.assert_array_equal(
        restored[:, 29:31], np.broadcast_to(state[29:31], (2, 2))
    )
    np.testing.assert_array_equal(restored[:, 31:34], actions[:, 29:32])


def test_restore_legacy_head_model_preserves_unpredicted_chassis():
    module = _load_policy_module()
    head_layout = dict(CHASSIS_WITHOUT_HEAD_LAYOUT)
    head_layout.pop("chassis")
    head_layout["head"] = (29, 31)
    actions = np.arange(3 * 31, dtype=np.float32).reshape(3, 31)
    state = np.arange(34, dtype=np.float32) + 1000

    restored = module.restore_actions_to_state_layout(actions, state, head_layout)

    np.testing.assert_array_equal(restored[:, :31], actions)
    np.testing.assert_array_equal(
        restored[:, 31:34], np.broadcast_to(state[31:34], (3, 3))
    )


def test_restore_rejects_wrong_compact_action_dimension():
    module = _load_policy_module()

    with pytest.raises(ValueError, match="Expected compact action dim 32"):
        module.restore_actions_to_state_layout(
            np.zeros((4, 31)), np.zeros(34), CHASSIS_WITHOUT_HEAD_LAYOUT
        )


def test_select_state_for_action_layout_skips_head_and_keeps_chassis():
    module = _load_policy_module()
    state = np.arange(34, dtype=np.float64) + 1000

    compact = module.select_state_for_action_layout(
        state, CHASSIS_WITHOUT_HEAD_LAYOUT
    )

    assert compact.shape == (32,)
    np.testing.assert_array_equal(compact[:29], state[:29])
    np.testing.assert_array_equal(compact[29:32], state[31:34])


def test_post_process_restores_chassis_delta_against_chassis_state():
    module = _load_policy_module()
    state = np.arange(34, dtype=np.float64) + 1000
    delta_actions = np.zeros((2, 32), dtype=np.float32)
    delta_actions[:, 29:32] = [0.1, -0.2, 0.3]

    class DeltaChassisProcessor:
        action_valid_dim = CHASSIS_WITHOUT_HEAD_LAYOUT

        def post_process(self, actions, compact_state, dataset_name):
            assert dataset_name == "astribot"
            np.testing.assert_array_equal(compact_state[:29], state[:29])
            np.testing.assert_array_equal(
                compact_state[29:32], state[31:34]
            )
            absolute = np.asarray(actions).copy()
            absolute[:, 29:32] += compact_state[29:32]
            return absolute

    policy = module.Policy.__new__(module.Policy)
    policy._processor = DeltaChassisProcessor()

    restored = policy._post_process_actions(
        delta_actions, state, "astribot"
    )

    assert restored.shape == (2, 34)
    np.testing.assert_array_equal(
        restored[:, 29:31], np.broadcast_to(state[29:31], (2, 2))
    )
    np.testing.assert_allclose(
        restored[:, 31:34],
        np.broadcast_to(
            state[31:34] + [0.1, -0.2, 0.3], (2, 3)
        ),
    )
