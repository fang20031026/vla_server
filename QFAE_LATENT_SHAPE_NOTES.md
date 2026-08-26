# QFAE latent shape notes

This server does not treat the external latent token count as a fixed code constant.

Resolution order in `src/serving/serve_policy.py`:

1. Read `ENCODER_DIR/config.json` when `--encoder_checkpoint` is set.
2. Read `CHECKPOINT_DIR/config.json`.
3. Fall back to `--qfae-num-latents-fallback` and `--qfae-latent-dim-fallback`.

`scripts/infer/infer_pi05_qfae_encoder.sh` and `scripts/infer/infer_pi05_qfae.sh` own the fallback defaults:

```bash
QFAE_NUM_LATENTS="${QFAE_NUM_LATENTS:-48}"
QFAE_LATENT_DIM="${QFAE_LATENT_DIM:-1152}"
```

For normal exported QFAE checkpoints, leave the fallback alone and let the checkpoint config decide. Change the shell fallback only for old or incomplete checkpoints whose config cannot expose `num_query_tokens` and `latent_dim`.

## Zero-shot Pi0.5 wrapper

Use `scripts/tools/create_pi05_share_vision_zeroshot_checkpoint.py` to wrap a regular `model_type=pi05` checkpoint as `model_type=pi05_share_vision` for inference-only latent injection. The wrapper does not include Stage2-trained latent weights and does not embed a StageA encoder; the independent exported encoder is still loaded separately through `ENCODER_DIR` in `scripts/infer/infer_pi05_qfae_encoder.sh`.
