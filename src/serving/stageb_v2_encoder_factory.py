"""Shared sender selection for full-policy and latent-only v2 services."""
from src.serving.stageb_v2_checkpoint import is_raw_sender, read_config


def create_sender(checkpoint, processor, device="cuda"):
    root, config = read_config(checkpoint)
    if is_raw_sender(config):
        from src.serving.stageb_v2_raw_encoder import StageBV2RawEncoder
        return StageBV2RawEncoder(root, processor, device)

    sender = config["sender_config"]
    num_cameras = sender.get("visual_compression_num_cameras", 1)
    camera_names = sender.get("visual_compression_camera_names")
    if camera_names is None:
        if num_cameras != 1:
            raise ValueError(
                "Checkpoint omits visual_compression_camera_names but declares "
                f"{num_cameras} cameras"
            )
        camera_names = ["head"]
    if num_cameras == 1 and camera_names == ["head"]:
        from src.serving.stageb_v2_encoder import StageBV2Encoder
        return StageBV2Encoder(root, processor, device)
    from src.serving.stageb_v2_encoder_multicam import StageBV2EncoderMultiCam
    return StageBV2EncoderMultiCam(root, processor, device)


def encode_sender(encoder, images, prompt=None):
    if not encoder.requires_prompt:
        return encoder.encode(images)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Observation is missing a nonempty prompt")
    return encoder.encode(images, prompt=prompt)
