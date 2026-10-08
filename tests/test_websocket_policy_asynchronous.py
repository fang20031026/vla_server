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


def test_expand_actions_to_full_layout_scatters_packed_chassis_actions():
    module = _load_async_server_module()
    actions = np.arange(32 * 32, dtype=np.float64).reshape(32, 32)
    state = np.arange(34, dtype=np.float64)
    action_valid_dim = {
        "torso": (0, 9),
        "left_arm": (9, 18),
        "left_gripper": (18, 19),
        "right_arm": (19, 28),
        "right_gripper": (28, 29),
        "chassis": (31, 34),
    }

    expanded = module._expand_actions_to_full_layout(
        actions, state, action_valid_dim
    )

    assert expanded.shape == (32, 34)
    np.testing.assert_array_equal(expanded[:, :29], actions[:, :29])
    np.testing.assert_array_equal(expanded[:, 29:31], np.tile(state[29:31], (32, 1)))
    np.testing.assert_array_equal(expanded[:, 31:34], actions[:, 29:32])


def test_action_and_latent_snapshots_have_independent_commit_markers():
    module = _load_async_server_module()
    config = module.BufferConfig(
        head_img_size=(1,),
        left_img_size=(1,),
        right_img_size=(1,),
        state_size=(1,),
        action_size=(2, 3),
        prompt_size=1,
        qfae_latents_size=(2, 4),
        output_qfae_latents=True,
    )
    buffers = module.SharedBuffers.create(config)
    worker = module.SubAndPubWorker(
        host="127.0.0.1", port=0, buffers=buffers, use_prompt=False, prompt_size=1
    )

    try:
        actions = np.full((2, 3), 1.0, dtype=np.float64)
        latents = np.full((2, 4), 10.0, dtype=np.float32)
        buffers.output_action.write(actions)
        buffers.output_timestamp.write(np.array([100.0], dtype=np.float64))
        buffers.output_qfae_latents.write(latents)
        buffers.output_qfae_latents_timestamp.write(
            np.array([101.0], dtype=np.float64)
        )
        buffers.output_qfae_latents_valid.write(np.array([1], dtype=np.uint8))

        # Neither payload is visible before its own commit marker advances.
        assert worker._read_output_snapshot(last_frame_id=0) is None
        assert worker._read_latent_snapshot(last_generation=0) is None

        buffers.output_qfae_latents_generation.write(
            np.array([1], dtype=np.uint64)
        )
        latent_snapshot = worker._read_latent_snapshot(last_generation=0)
        assert latent_snapshot is not None
        assert latent_snapshot["type"] == "qfae_latent"
        assert latent_snapshot["latent_generation"] == 1
        assert latent_snapshot["source_obs_timestamp"] == 101.0
        np.testing.assert_array_equal(latent_snapshot["qfae_latents"], latents)
        # A latent commit does not make an unfinished action visible.
        assert worker._read_output_snapshot(last_frame_id=0) is None

        buffers.output_frame_id.write(np.array([1], dtype=np.uint64))
        action_snapshot = worker._read_output_snapshot(last_frame_id=0)
        assert action_snapshot is not None
        assert action_snapshot["frame_id"] == 1
        assert action_snapshot["obs_timestamp"] == 100.0
        np.testing.assert_array_equal(action_snapshot["actions"], actions)
        assert "qfae_latents" not in action_snapshot
    finally:
        buffers.close()


def test_qfae_limiter_uses_each_generation_at_most_twice_and_never_regresses():
    module = _load_async_server_module()
    limiter = module.QfaeLatentUseLimiter(max_uses=2)

    assert limiter.decide(10) == (True, "used_new", 1)
    assert limiter.decide(10) == (True, "used_reuse", 2)
    assert limiter.decide(10) == (False, "skip_exhausted", 0)

    # A newer latent immediately invalidates the old generation.
    assert limiter.decide(11) == (True, "used_new", 1)
    assert limiter.decide(10) == (False, "skip_regressed_generation", 0)
    assert limiter.decide(11) == (True, "used_reuse", 2)
    assert limiter.decide(11) == (False, "skip_exhausted", 0)

    limiter.reset()
    assert limiter.decide(None) == (False, "missing", 0)
    assert limiter.decide(10) == (True, "used_new", 1)


def test_input_buffer_commits_latent_and_generation_together():
    module = _load_async_server_module()
    config = module.BufferConfig(
        head_img_size=(1,),
        left_img_size=(1,),
        right_img_size=(1,),
        state_size=(1,),
        action_size=(1, 1),
        prompt_size=1,
        use_prompt=False,
        use_qfae_latents=True,
        qfae_latents_size=(2, 4),
    )
    buffers = module.SharedBuffers.create(config)
    worker = module.SubAndPubWorker(
        host="127.0.0.1", port=0, buffers=buffers, use_prompt=False, prompt_size=1
    )
    base_obs = {
        "state": np.array([1.0]),
        "images": {
            "cam_high": np.array([2.0]),
            "cam_left_wrist": np.array([3.0]),
            "cam_right_wrist": np.array([4.0]),
        },
        "obs_timestamp": 10.0,
    }

    try:
        obs = dict(base_obs)
        obs["images"] = dict(base_obs["images"])
        obs["qfae_latents"] = np.full((2, 4), 7.0, dtype=np.float32)
        obs["qfae_latents_generation"] = 9
        worker._write_observation_to_buffers(obs)

        assert bool(buffers.qfae_latents_valid.read()[0])
        assert int(buffers.qfae_latents_generation.read()[0]) == 9
        np.testing.assert_array_equal(
            buffers.qfae_latents.read(), np.full((2, 4), 7.0, dtype=np.float32)
        )

        missing = dict(base_obs)
        missing["images"] = dict(base_obs["images"])
        missing["obs_timestamp"] = 11.0
        worker._write_observation_to_buffers(missing)
        assert not bool(buffers.qfae_latents_valid.read()[0])

        # Invalid latent is rejected before timestamp or any other field commits.
        malformed = dict(base_obs)
        malformed["images"] = dict(base_obs["images"])
        malformed["obs_timestamp"] = 12.0
        malformed["qfae_latents"] = np.ones((1, 4), dtype=np.float32)
        malformed["qfae_latents_generation"] = 10
        with pytest.raises(ValueError, match="qfae_latents shape"):
            worker._write_observation_to_buffers(malformed)
        assert float(buffers.input_timestamp.read()[0]) == 11.0
    finally:
        buffers.close()


def test_real_inference_path_consumes_same_latent_only_twice():
    module = _load_async_server_module()

    class FakePolicy:
        def __init__(self):
            self.received = []

        def infer(self, obs):
            self.received.append(obs.get("qfae_latents"))
            return {"actions": np.zeros((32, 31), dtype=np.float64)}

        def reset(self):
            pass

    config = module.BufferConfig(
        head_img_size=(1,), left_img_size=(1,), right_img_size=(1,),
        state_size=(34,), action_size=(32, 34), prompt_size=1,
        use_prompt=False, use_qfae_latents=True, qfae_latents_size=(2, 4),
    )
    buffers = module.SharedBuffers.create(config)
    server = object.__new__(module.WebsocketPolicyServerAsynchronous)
    server._policy = FakePolicy()
    server._config = config
    server._buffers = buffers
    server._output_frame_id = 0
    server._qfae_limiter = module.QfaeLatentUseLimiter(max_uses=2)
    server._qfae_stats_every = 0
    server._qfae_log_each_inference = False
    server._qfae_total_inferences = 0
    server._qfae_stats = {
        "used_new": 0, "used_reuse": 0, "missing": 0,
        "skip_exhausted": 0, "skip_regressed_generation": 0,
    }

    try:
        buffers.state.write(np.zeros(34, dtype=np.float64))
        buffers.head.write(np.zeros(1, dtype=np.float32))
        buffers.left.write(np.zeros(1, dtype=np.float32))
        buffers.right.write(np.zeros(1, dtype=np.float32))
        buffers.qfae_latents_valid.write(np.array([1], dtype=np.uint8))

        # Same generation: first two model calls receive it, third does not.
        # Generation 2 then supersedes 1; a later regression to 1 is rejected.
        last_timestamp = None
        for timestamp, generation in enumerate([1, 1, 1, 2, 1], start=1):
            buffers.qfae_latents.write(
                np.full((2, 4), generation, dtype=np.float32)
            )
            buffers.qfae_latents_generation.write(
                np.array([generation], dtype=np.uint64)
            )
            buffers.input_timestamp.write(
                np.array([float(timestamp)], dtype=np.float64)
            )
            snapshot = server._read_latest_observation(
                last_timestamp, for_action=True
            )
            assert snapshot is not None
            last_timestamp = snapshot["obs_timestamp"]
            server._process_inference(snapshot)

        assert [value is not None for value in server._policy.received] == [
            True, True, False, True, False
        ]
        assert server._qfae_stats == {
            "used_new": 2,
            "used_reuse": 1,
            "missing": 0,
            "skip_exhausted": 1,
            "skip_regressed_generation": 1,
        }
    finally:
        buffers.close()


def test_independent_encoder_commits_latent_without_an_action_result():
    module = _load_async_server_module()

    class FakeVisualEncoder:
        def encode(self, images):
            assert set(images) == {"cam_high", "cam_left_wrist", "cam_right_wrist"}
            return np.full((2, 4), 3.0, dtype=np.float32), 5.0

    config = module.BufferConfig(
        head_img_size=(1,), left_img_size=(1,), right_img_size=(1,),
        state_size=(1,), action_size=(1, 1), prompt_size=1,
        use_prompt=False, output_qfae_latents=True, qfae_latents_size=(2, 4),
    )
    buffers = module.SharedBuffers.create(config)
    server = object.__new__(module.WebsocketPolicyServerAsynchronous)
    server._config = config
    server._buffers = buffers
    server._visual_encoder = FakeVisualEncoder()
    server._latent_generation = 0
    snapshots = iter([
        {
            "obs_timestamp": 42.0,
            "obs_head": np.array([1.0], dtype=np.float32),
            "obs_left": np.array([2.0], dtype=np.float32),
            "obs_right": np.array([3.0], dtype=np.float32),
        }
    ])
    server._read_latest_observation = lambda *args, **kwargs: next(snapshots)

    try:
        with pytest.raises(StopIteration):
            server._run_encoder_loop()
        assert int(buffers.output_qfae_latents_generation.read()[0]) == 1
        assert float(buffers.output_qfae_latents_timestamp.read()[0]) == 42.0
        np.testing.assert_array_equal(
            buffers.output_qfae_latents.read(),
            np.full((2, 4), 3.0, dtype=np.float32),
        )
        # The action commit marker remains untouched.
        assert int(buffers.output_frame_id.read()[0]) == 0
    finally:
        buffers.close()
