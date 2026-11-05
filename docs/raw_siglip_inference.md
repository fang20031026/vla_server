# Stage-B v2 raw SigLIP inference

Checkpoints with `use_raw_sender=true` and `sender_config.use_raw_siglip=true`
use `StageBV2RawEncoder`. It loads the checkpoint's
`sender.feature_extractor.vit.*` weights and sends head-camera
`last_hidden_state` tokens after the configured padding-token slice. It does
not load query encoders or a text encoder. The receiver continues to load its
trained `receiver.qfae_proj` and accepts the tokens as `qfae_latents`.

For `box/raw/checkpoint-10000`, the image resolution is 224×224, the token
slice is `[48:208]`, and the transmitted array is **(160, 1152), float32**.
The sender needs only the current head image; the full action policy still
needs its normal local observations and task prompt.

## Run

From the repository root, start the full action and token service:

```bash
CHECKPOINT_DIR=/mnt/nfs_share/temp-data/frank_data/ckpt/multibot_v2/box/raw/checkpoint-10000 \
bash scripts/infer/infer_stageb_v2.sh
```

Or start only the token service (default port 9011):

```bash
CHECKPOINT_DIR=/mnt/nfs_share/temp-data/frank_data/ckpt/multibot_v2/box/raw/checkpoint-10000 \
bash scripts/infer/infer_stageb_v2_latent_only.sh
```

Both entrypoints automatically select the sender from checkpoint flags. Normal
language-conditioned checkpoints retain their single-camera or multi-camera
encoders. A raw checkpoint does not need `sender_text/` assets. Do not edit its
flags to force it through the language-conditioned encoder.

## Client configuration

Set the effective publish and subscribe configuration on both clients to:

```yaml
num_latents: 160
latent_dim: 1152
```

For `astribot_eval/config/qfae_latents_config.yaml`, these fields are under
`latents_params`. If the launcher supplies direct publish/subscribe settings,
update those overrides as well. The client validates the exact shape and byte
count; an old value such as 32 or 48 will reject these tokens. The message type
`qfae_latent`, field `qfae_latents`, generation numbers, and observation timestamps
use the existing protocol.

The latent-only endpoint accepts the existing `sender` / `latent_receiver`
roles and head images under `images.cam_high` (or top-level `cam_high`). A raw
sender observation does not require a prompt; language-conditioned encoders
still do.

## Checks

```bash
python -m pytest tests/test_stageb_v2_raw.py -q
python -m pytest tests/test_stageb_v2.py tests/test_websocket_policy_asynchronous.py -q
```

The raw sender also accepts `--encoder-device cpu` for numerical validation;
the normal full action service is intended for CUDA deployment.
