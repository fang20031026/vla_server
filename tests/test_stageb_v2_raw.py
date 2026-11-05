"""Raw sender numerics, deployment dispatch, and wire compatibility."""
import asyncio
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from transformers import SiglipVisionConfig, SiglipVisionModel

from src.serving import stageb_v2_encoder_factory as factory
from src.serving import stageb_v2_raw_encoder as raw_module
from src.serving import serve_stageb_v2 as full_service
from src.serving import serve_stageb_v2_latent_only as latent_service
from src.serving.stageb_v2_checkpoint import read_config
from src.utils.BaseProcessor import BaseProcessor


def raw_config():
    return dict(
        model_type="pi05_share_vision_v2", use_raw_sender=True,
        prefix_latent_camera_mode="all", receiver_config={"qfae_latent_dim": 8},
        sender_config=dict(
            use_raw_siglip=True, use_language_branch=False,
            visual_compression_num_cameras=1, visual_compression_camera_names=["head"],
            num_query_tokens=8, latent_dim=8, visual_history_offsets=[0],
            visual_compression_remove_image_padding=[4, 12],
            vision_intermediate_size=16, vision_projection_dim=8,
        ),
    )


@pytest.fixture
def raw_checkpoint(tmp_path, monkeypatch):
    config = raw_config()
    (tmp_path / "config.json").write_text(json.dumps(config))
    processor_dir = tmp_path / "sender_assets/processor"
    processor_dir.mkdir(parents=True)
    (processor_dir / "processor_config.json").write_text(json.dumps(dict(
        key_mapping={"images": {"head": "external_cam_0"}}, image_resolution={"head": [16, 16]},
    )))
    vision = SiglipVisionConfig(
        image_size=16, patch_size=4, hidden_size=8, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=2, vision_use_head=False,
    )
    vision._attn_implementation = "eager"
    reference = SiglipVisionModel(vision).eval()
    weights = {"sender.feature_extractor.vit." + k: v for k, v in reference.state_dict().items()}
    # Old training heads may remain in raw checkpoints. They must not be loaded.
    weights["sender.encoders.0.unused"] = torch.full((2, 2), float("nan"))
    save_file(weights, tmp_path / "model.safetensors")
    monkeypatch.setattr(raw_module, "PaliGemmaConfig", lambda: SimpleNamespace(vision_config=vision))
    processor = SimpleNamespace(
        key_mapping={"images": {"head": "cam_high"}},
        action_valid_dim={"arm": (0, 7)},
        create_image_transform=BaseProcessor.create_image_transform,
    )
    return tmp_path, processor, reference


def test_raw_output_is_exact_siglip_slice_without_prompt(raw_checkpoint):
    root, processor, reference = raw_checkpoint
    encoder = factory.create_sender(root, processor, "cpu")
    assert isinstance(encoder, raw_module.StageBV2RawEncoder)
    assert encoder.latent_shape == (8, 8)
    assert not encoder.requires_prompt
    image = np.random.default_rng(3).random((3, 16, 16), dtype=np.float32)
    pixels = encoder._image_transform({"cam_high": image})["cam_high"].unsqueeze(0)
    with torch.inference_mode():
        expected = reference(pixel_values=pixels).last_hidden_state[:, 4:12].squeeze(0).numpy()
    actual, elapsed_ms = factory.encode_sender(encoder, {"cam_high": image})
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.float32 and elapsed_ms >= 0
    assert not hasattr(encoder, "text_model") and not hasattr(encoder, "encoder")
    with pytest.raises(ValueError, match="Nonfinite"):
        encoder.encode({"cam_high": np.full_like(image, np.nan)})


@pytest.mark.parametrize("change, message", [
    ({"num_query_tokens": 7}, "produce"),
    ({"visual_compression_remove_image_padding": [4, 20]}, "within"),
])
def test_raw_rejects_shape_mismatch_before_weights(raw_checkpoint, change, message):
    root, processor, _ = raw_checkpoint
    config = raw_config()
    config["sender_config"].update(change)
    (root / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match=message):
        factory.create_sender(root, processor, "cpu")


@pytest.mark.parametrize("change, message", [
    ({"use_raw_siglip": False}, "disagree"),
    ({"use_language_branch": True}, "language branch"),
    ({"visual_compression_camera_names": ["right_wrist"]}, "head camera"),
    ({"visual_history_offsets": [-1, 0]}, "history"),
    ({"visual_compression_remove_image_padding": [12, 4]}, "slice"),
])
def test_invalid_raw_contract_rejected(tmp_path, change, message):
    config = raw_config()
    config["sender_config"].update(change)
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match=message):
        read_config(tmp_path)


@pytest.mark.parametrize("cameras, expected", [
    (None, "single"), (["head"], "single"), (["right_wrist"], "multi"),
    (["head", "left_wrist", "right_wrist"], "multi"),
])
def test_normal_checkpoint_keeps_encoder_selection(tmp_path, monkeypatch, cameras, expected):
    config = raw_config()
    config.pop("use_raw_sender")
    sender = config["sender_config"]
    sender.pop("use_raw_siglip")
    sender.update(use_language_branch=True, visual_compression_camera_names=cameras,
                  visual_compression_num_cameras=len(cameras or ["head"]),
                  num_query_tokens=[8] * len(cameras or ["head"]))
    (tmp_path / "config.json").write_text(json.dumps(config))
    monkeypatch.setitem(sys.modules, "src.serving.stageb_v2_encoder",
                        SimpleNamespace(StageBV2Encoder=lambda *args: "single"))
    monkeypatch.setitem(sys.modules, "src.serving.stageb_v2_encoder_multicam",
                        SimpleNamespace(StageBV2EncoderMultiCam=lambda *args: "multi"))
    assert factory.create_sender(tmp_path, object()) == expected


def test_language_sender_still_requires_and_receives_prompt():
    encoder = SimpleNamespace(requires_prompt=True, encode=lambda images, prompt: prompt)
    with pytest.raises(ValueError, match="nonempty prompt"):
        factory.encode_sender(encoder, {})
    assert factory.encode_sender(encoder, {}, "pick up box") == "pick up box"


def test_both_entrypoints_select_raw_and_use_actual_shape(raw_checkpoint, monkeypatch):
    root, processor, _ = raw_checkpoint
    monkeypatch.setattr(full_service.Pi05Processor, "from_pretrained", lambda *a, **kw: processor)
    monkeypatch.setattr(full_service, "load_receiver", lambda *args: object())
    monkeypatch.setattr(full_service, "Policy", lambda *a, **kw: SimpleNamespace(metadata=kw["metadata"]))
    policy, encoder = full_service.create_components(full_service.Args(
        checkpoint=str(root), device="cpu", encoder_device="cpu", warm_up=False,
    ))
    assert policy.metadata["qfae_latents_size"] == [8, 8]
    assert isinstance(encoder, raw_module.StageBV2RawEncoder)
    encoder_only = latent_service.create_encoder(latent_service.Args(
        checkpoint=str(root), encoder_device="cpu", warm_up=False,
    ))
    assert isinstance(encoder_only, raw_module.StageBV2RawEncoder)


def test_latent_only_sends_raw_tokens_without_prompt(monkeypatch):
    # Keep this protocol test independent of executor/thread scheduling.
    async def run_inline(function, *args):
        return function(*args)

    monkeypatch.setattr(latent_service.asyncio, "to_thread", run_inline)
    tokens = np.arange(160 * 1152, dtype=np.float32).reshape(160, 1152)
    encoder = SimpleNamespace(
        requires_prompt=False, required_cameras=("head",), _head_key="cam_high",
        encode=lambda images: (tokens, 1.0),
    )
    server = latent_service.LatentOnlyServer(encoder)
    observations = iter([dict(images={"cam_high": np.zeros((3, 224, 224))}, obs_timestamp=123.)])
    responses = []

    class Sender:
        remote_address = "test"

        async def recv(self):
            try:
                return server.packer.pack(next(observations))
            except StopIteration:
                raise asyncio.CancelledError

    class Receiver:
        async def send(self, value):
            responses.append(latent_service.msgpack_numpy.unpackb(value))

    server.latent_receivers.add(Receiver())
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(server.handle_sender(Sender()))
    assert len(responses) == 1
    assert responses[0]["latent_generation"] == 1
    assert responses[0]["source_obs_timestamp"] == 123.
    np.testing.assert_array_equal(responses[0]["qfae_latents"], tokens)
