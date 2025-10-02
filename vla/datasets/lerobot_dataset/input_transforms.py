import dataclasses
import numpy as np
import einops
from typing import ClassVar
from vla.datasets.lerobot_dataset import transforms

@dataclasses.dataclass(frozen=True)
class AstribotS1Inputs(transforms.DataTransformFn):
    """Inputs for the Astribot S1 VLA policy."""
    action_dim: int    # The action dimension of the model. Will be used to pad state and actions.
    EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = ("cam_high", "cam_left_wrist", "cam_right_wrist")
    action_range: tuple[int, int] = (0, 24)

    def __call__(self, data: dict) -> dict:
        in_images = data["images"]
        if set(in_images) - set(self.EXPECTED_CAMERAS):
            raise ValueError(f"Expected images to contain {self.EXPECTED_CAMERAS}, got {tuple(in_images)}")

        for name, image in in_images.items():
            image = np.asarray(image)
            if np.issubdtype(image.dtype, np.floating):
                image = (255 * image).astype(np.uint8)
            image = einops.rearrange(image, "c h w -> h w c")
            in_images[name] = image

        # Assume that head image always exists.
        images = {"head": in_images["cam_high"]}
        image_masks = {"head": np.True_}

        # Add the extra images.
        extra_image_names = {
            "left wrist": "cam_left_wrist",
            "right wrist": "cam_right_wrist",
        }

        for dest, source in extra_image_names.items():
            if source in in_images:
                images[dest] = in_images[source]
                image_masks[dest] = np.True_
            else:
                images[dest] = np.zeros_like(in_images["head"])
                image_masks[dest] = np.False_

        inputs = {
            "images": images,
            "image_masks": image_masks,
        }

        if "state" in data:
            state = np.asarray(data["state"])
            state = state[self.action_range[0]:self.action_range[1]]
            inputs["state"] = transforms.pad_to_dim(state, self.action_dim)

        # Actions are only available during training.
        if "actions" in data:
            actions = np.asarray(data["actions"])
            actions = actions[:, self.action_range[0]:self.action_range[1]]
            inputs["valid_actions_dim"] = actions.shape[-1]
            inputs["actions"] = transforms.pad_to_dim(actions, self.action_dim)

        if "action_is_pad" in data:
            action_is_pad = np.asarray(data["action_is_pad"])
            action_is_pad = action_is_pad[self.action_range[0]:self.action_range[1]]
            inputs["action_is_pad"] = transforms.pad_to_dim(action_is_pad, self.action_dim)

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class AstribotS1Outputs(transforms.DataTransformFn):
    """Outputs for the S1Lockfreedom policy."""
    action_range: tuple[int, int] = (0, 24)
    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"])
        actions = actions[:, 0:self.action_range[1] - self.action_range[0]]
        return {"actions": actions}

