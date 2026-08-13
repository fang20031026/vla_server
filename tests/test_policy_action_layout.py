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


def test_known_checkpoint_mask_is_repaired_and_transforms_are_rebuilt():
    module = _load_policy_module()

    class Processor:
        action_valid_dim = {
            name: list(value) for name, value in CHASSIS_WITHOUT_HEAD_LAYOUT.items()
        }
        action_delta_mask = (9, 9, -1, 9, -1, -2, 3)

        def __init__(self):
            self.input_builds = 0
            self.output_builds = 0

        def build_input_transforms(self):
            self.input_builds += 1
            return ("input", self.input_builds)

        def build_output_transforms(self):
            self.output_builds += 1
            return ("output", self.output_builds)

    processor = Processor()

    assert module.apply_checkpoint_compatibility(processor)
    assert processor.action_delta_mask == (9, 9, -1, 9, -1, -3)
    assert processor.input_transforms == ("input", 1)
    assert processor.output_transforms == ("output", 1)


def test_unrelated_checkpoint_mask_is_not_changed():
    module = _load_policy_module()
    processor = types.SimpleNamespace(
        action_valid_dim={"torso": (0, 9)},
        action_delta_mask=(9,),
    )

    assert not module.apply_checkpoint_compatibility(processor)
    assert processor.action_delta_mask == (9,)
