"""Focused loader, language dispatch, and temporal-contract regression checks."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from test_websocket_policy_asynchronous import _load_async_server_module

ROOT = Path(__file__).resolve().parents[1]


def load_file(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src/serving" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_selective_loading_does_not_include_training_heads(tmp_path):
    loader = load_file("stageb_v2_checkpoint")
    save_file({"sender.encoders.0.weight": torch.ones(2, 3),
               "sender.delta_predictors.0.weight": torch.zeros(4, 4)}, tmp_path / "model-1.safetensors")
    save_file({"receiver.weight": torch.ones(3, 2)}, tmp_path / "model-2.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "sender.encoders.0.weight": "model-1.safetensors",
        "sender.delta_predictors.0.weight": "model-1.safetensors",
        "receiver.weight": "model-2.safetensors"}}))
    weights = loader.load_component(tmp_path, "sender.encoders.0.")
    assert list(weights) == ["weight"]
    torch.testing.assert_close(weights["weight"], torch.ones(2, 3))
    with pytest.raises(ValueError, match="no sender.text_encoder"):
        loader.load_component(tmp_path, "sender.text_encoder.")


def test_strict_assignment_rejects_missing_and_wrong_shape():
    loader = load_file("stageb_v2_checkpoint")
    with pytest.raises(RuntimeError, match="Missing key"):
        loader.assign_weights(torch.nn.Linear(3, 2), {"weight": torch.ones(2, 3)})
    with pytest.raises(RuntimeError, match="size mismatch"):
        loader.assign_weights(torch.nn.Linear(3, 2), {"weight": torch.ones(3, 3), "bias": torch.ones(2)})


def test_tied_weights_and_learned_projection_are_preserved():
    loader = load_file("stageb_v2_checkpoint")
    model = torch.nn.Module()
    model.embedding = torch.nn.Embedding(5, 3)
    model.output = torch.nn.Linear(3, 5, bias=False)
    model.output.weight = model.embedding.weight
    model.qfae_proj = torch.nn.Linear(3, 3)
    weights = {"embedding.weight": torch.full((5, 3), 2.),
               "qfae_proj.weight": torch.full((3, 3), 7.), "qfae_proj.bias": torch.ones(3)}
    loader.assign_weights(model, weights)
    torch.testing.assert_close(model.output.weight, weights["embedding.weight"])
    torch.testing.assert_close(model.qfae_proj.weight, weights["qfae_proj.weight"])


@pytest.mark.parametrize("change, message", [
    ({"visual_history_offsets": [-1, 0]}, "history"),
    ({"use_language_branch": "yes"}, "use_language_branch must be a boolean"),
    ({"num_query_tokens": 32}, "must be a list"),
    ({"visual_compression_num_cameras": 3}, "must match num_cameras"),
])
def test_unsupported_contract_fails_before_loading_weights(tmp_path, change, message):
    loader = load_file("stageb_v2_checkpoint")
    sender = dict(visual_compression_num_cameras=1, num_query_tokens=[32],
                  visual_history_offsets=[0], use_language_branch=True, latent_dim=1152)
    sender.update(change)
    (tmp_path / "config.json").write_text(json.dumps(dict(model_type="pi05_share_vision_v2",
        sender_config=sender, receiver_config={"qfae_latent_dim": 1152}, prefix_latent_camera_mode="all")))
    with pytest.raises(ValueError, match=message):
        loader.read_config(tmp_path)


def _write_sender_weights(root, keys):
    save_file({k: torch.zeros(1) for k in keys}, root / "model.safetensors")


@pytest.mark.parametrize("declared, keys, text_dir", [
    (True, ["sender.text_encoder.text_model.w", "sender.encoders.0.language_proj.weight"], True),
    (False, ["sender.encoders.0.input_proj.weight", "sender.siglip_teacher.model.w"], False),
])
def test_language_branch_follows_checkpoint(tmp_path, declared, keys, text_dir):
    loader = load_file("stageb_v2_checkpoint")
    _write_sender_weights(tmp_path, keys)
    if text_dir:
        (tmp_path / "sender_text").mkdir()
    config = {"sender_config": {"use_language_branch": declared}}
    assert loader.uses_language(tmp_path, config) is declared


@pytest.mark.parametrize("declared, keys, text_dir, message", [
    (True, ["sender.encoders.0.input_proj.weight"], True, "disagrees with checkpoint weights"),
    (False, ["sender.text_encoder.text_model.w", "sender.encoders.0.language_proj.weight"], False,
     "disagrees with checkpoint weights"),
    (True, ["sender.text_encoder.text_model.w", "sender.encoders.0.language_proj.weight"], False,
     "missing sender_text"),
])
def test_language_branch_mismatch_fails(tmp_path, declared, keys, text_dir, message):
    loader = load_file("stageb_v2_checkpoint")
    _write_sender_weights(tmp_path, keys)
    if text_dir:
        (tmp_path / "sender_text").mkdir()
    with pytest.raises(ValueError, match=message):
        loader.uses_language(tmp_path, {"sender_config": {"use_language_branch": declared}})


def test_legacy_encoder_keeps_original_signature():
    module = _load_async_server_module()
    class Legacy:
        def encode(self, images):
            return images, 1.
    images = {"head": np.zeros((3, 2, 2))}
    assert module._encode_latest_visual(Legacy(), images, {})[0] is images


def test_v2_encoder_gets_local_snapshot_prompt():
    module = _load_async_server_module()
    class Language:
        requires_prompt = True
        def encode(self, images, prompt):
            return prompt, 1.
    prompt = "Pick red marker".encode() + b"\0unused"
    assert module._encode_latest_visual(Language(), {}, {"obs_prompt": np.frombuffer(prompt, dtype=np.uint8)})[0] == "Pick red marker"
    with pytest.raises(ValueError, match="local observation prompt"):
        module._encode_latest_visual(Language(), {}, {})


def test_query_encoder_uses_prompt_and_validates_history():
    from types import SimpleNamespace
    layers = load_file("stageb_v2_layers")
    cfg = SimpleNamespace(latent_dim=8, num_heads=2, mlp_ratio=2., drop_rate=0.,
                          attn_drop_rate=0., encoder_depth=1, visual_history_offsets=[0])
    encoder = layers.QueryEncoder(8, 2, cfg, language_dim=8).eval()
    image = torch.randn(1, 4, 8)
    mask = torch.zeros(1, 3, dtype=torch.bool)
    first = encoder(image, language_feats=torch.zeros(1, 3, 8), language_padding_mask=mask)
    second = encoder(image, language_feats=torch.ones(1, 3, 8), language_padding_mask=mask)
    assert first.shape == (1, 2, 8)
    assert not torch.allclose(first, second)
    weights = encoder.state_dict()
    weights["visual_history_offsets"] = torch.tensor([-1, 0])
    with pytest.raises(RuntimeError, match="history contract"):
        encoder.load_state_dict(weights)


def test_encoder_snapshot_captures_matching_prompt_under_observation_lock():
    from types import SimpleNamespace
    module = _load_async_server_module()
    class Buffer:
        def __init__(self, value): self.value = value
        def read(self): return self.value.copy()
    server = module.WebsocketPolicyServerAsynchronous.__new__(module.WebsocketPolicyServerAsynchronous)
    server._config = SimpleNamespace(use_prompt=True)
    server._visual_encoder = SimpleNamespace(requires_prompt=True)
    raw = np.frombuffer(b"Pick red marker\0", dtype=np.uint8)
    server._buffers = SimpleNamespace(input_timestamp=Buffer(np.array([1.])),
        head=Buffer(np.zeros(1)), left=Buffer(np.zeros(1)), right=Buffer(np.zeros(1)), prompt=Buffer(raw))
    snapshot = server._read_latest_observation(None, for_action=False)
    np.testing.assert_array_equal(snapshot["obs_prompt"], raw)
    assert server._read_latest_observation(1., for_action=False) is None
    server._visual_encoder = SimpleNamespace()
    assert "obs_prompt" not in server._read_latest_observation(None, for_action=False)
