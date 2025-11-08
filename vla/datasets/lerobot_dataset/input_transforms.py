import dataclasses
import numpy as np
import einops
import torch
from typing import ClassVar
from vla.datasets.lerobot_dataset import transforms

@dataclasses.dataclass(frozen=True)
class AstribotS1Inputs(transforms.DataTransformFn):
    """Inputs for the Astribot S1 VLA policy."""
    action_dim: int    # The action dimension of the model. Will be used to pad state and actions.
    EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = ("cam_high", "cam_left_wrist", "cam_right_wrist")
    action_range: tuple[int, int] = (0, 24)

    def __call__(self, data: dict) -> dict:
        inputs = {}
        if "images" in data:
            in_images = data["images"]
            if set(in_images) - set(self.EXPECTED_CAMERAS):
                raise ValueError(f"Expected images to contain {self.EXPECTED_CAMERAS}, got {tuple(in_images)}")

            # for name, image in in_images.items():
            #     image = np.asarray(image)
            #     if np.issubdtype(image.dtype, np.floating):
            #         image = (255 * image).astype(np.uint8)
            #     image = einops.rearrange(image, "c h w -> h w c")
            #     in_images[name] = image

            # Assume that head image always exists.
            images = {"head": in_images["cam_high"]}
            image_masks = {"head": torch.tensor(True)}

            # Add the extra images.
            extra_image_names = {
                "left wrist": "cam_left_wrist",
                "right wrist": "cam_right_wrist",
            }

            for dest, source in extra_image_names.items():
                if source in in_images:
                    images[dest] = in_images[source]
                    image_masks[dest] = torch.tensor(True)
                else:
                    images[dest] = np.zeros_like(in_images["head"])
                    image_masks[dest] = torch.tensor(False)

            inputs = {
                "images": images,
                "image_masks": image_masks,
            }

        if "state" in data:
            state = np.array(data["state"])
            state = state[self.action_range[0]:self.action_range[1]]
            inputs["state"] = transforms.pad_to_dim(state, self.action_dim)

        # Actions are only available during training.
        if "actions" in data:
            actions = np.array(data["actions"])
            actions = actions[:, self.action_range[0]:self.action_range[1]]
            inputs["valid_actions_dim"] = actions.shape[-1]
            inputs["actions"] = transforms.pad_to_dim(actions, self.action_dim)

        # if "action_is_pad" in data:
        #     action_is_pad = data["action_is_pad"]
        #     action_is_pad = action_is_pad[self.action_range[0]:self.action_range[1]]
        #     inputs["action_is_pad"] = transforms.pad_to_dim(action_is_pad, self.action_dim)

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


def _decode_s1(data: dict) -> dict:
    state = np.asarray(data["state"])

    def convert_image(img):
        img = np.asarray(img)
        # Convert to uint8 if using float images.
        if np.issubdtype(img.dtype, np.floating):
            img = (255 * img).astype(np.uint8)
        
        return einops.rearrange(img, "c h w -> h w c")   # Convert from [channel, height, width] to [height, width, channel].

    images = data["images"]
    images_dict = {name: convert_image(img) for name, img in images.items()}

    data["images"] = images_dict
    data["state"] = state

    if "state_for_fast" in data:
        state_for_fast = np.asarray(data["state_for_fast"])
        images_for_fast = data["images_for_fast"]
        images_dict_for_fast = {name: convert_image(img) for name, img in images_for_fast.items()}
        data["images_for_fast"] = images_dict_for_fast
        data["state_for_fast"] = state_for_fast

    return data


@dataclasses.dataclass(frozen=True)
class DualSystemInputs(transforms.DataTransformFn):
    """Inputs for the S1Lockfreedom policy."""
    action_dim: int    # The action dimension of the model. Will be used to pad state and actions.
    EXPECTED_CAMERAS: ClassVar[tuple[str, ...]] = ("cam_high", "cam_left_wrist", "cam_right_wrist")
    action_range: tuple[int, int] = (0, 24)

    def __call__(self, data: dict) -> dict:
        data = _decode_s1(data)
        state = transforms.pad_to_dim(data["state"], self.action_dim)  # Get the state. We are padding from 14 to the model action dim.

        in_images = data["images"]
        if set(in_images) - set(self.EXPECTED_CAMERAS):
            raise ValueError(f"Expected images to contain {self.EXPECTED_CAMERAS}, got {tuple(in_images)}")
        
        # Assume that base image always exists.
        base_image = in_images["cam_high"]
        images = {"base_0_rgb": base_image}
        image_masks = {"base_0_rgb": np.True_}

        # Add the extra images.
        extra_image_names = {
            "left_wrist_0_rgb": "cam_left_wrist",
            "right_wrist_0_rgb": "cam_right_wrist",
        }

        for dest, source in extra_image_names.items():
            if source in in_images:
                images[dest] = in_images[source]
                image_masks[dest] = np.True_
            else:
                images[dest] = np.zeros_like(base_image)
                image_masks[dest] = np.False_

        if "state_for_fast" in data:
            state_for_fast = transforms.pad_to_dim(data["state_for_fast"], self.action_dim)
            in_images_for_fast = data["images_for_fast"]
            if set(in_images_for_fast) - set(self.EXPECTED_CAMERAS):
                raise ValueError(f"Expected images to contain {self.EXPECTED_CAMERAS}, got {tuple(in_images_for_fast)}")
            base_image_for_fast = in_images_for_fast["cam_high"]
            images_for_fast = {"base_0_rgb": base_image_for_fast}
            image_masks_for_fast = {"base_0_rgb": np.True_}
            for dest, source in extra_image_names.items():
                if source in in_images_for_fast:
                    images_for_fast[dest] = in_images_for_fast[source]
                    image_masks_for_fast[dest] = np.True_
                else:
                    images_for_fast[dest] = np.zeros_like(base_image_for_fast)
                    image_masks_for_fast[dest] = np.False_
            inputs = {
                "images": images,
                "image_masks": image_masks,
                "state": state,
                "images_for_fast": images_for_fast,
                "image_masks_for_fast": image_masks_for_fast,
                "state_for_fast": state_for_fast,
            }
        else:
            inputs = {
                "images": images,
                "image_masks": image_masks,
                "state": state,
            }
        
        if "state" in data:
            state = np.asarray(data["state"])
            state = state[self.action_range[0]:self.action_range[1]]
            inputs["state"] = transforms.pad_to_dim(state, self.action_dim)
        if "state_for_fast" in data:
            state_for_fast = np.asarray(data["state_for_fast"])
            state_for_fast = state_for_fast[self.action_range[0]:self.action_range[1]]
            inputs["state_for_fast"] = transforms.pad_to_dim(state_for_fast, self.action_dim)
        
        # TODO: 丑陋的写法，只有快慢系统推理时被使用
        if "infer_state_for_slow" in data:
            infer_state_for_slow = np.asarray(data["infer_state_for_slow"])
            infer_state_for_slow = infer_state_for_slow[self.action_range[0]:self.action_range[1]]
            inputs["infer_state_for_slow"] = transforms.pad_to_dim(infer_state_for_slow, self.action_dim)

        # Actions are only available during training.
        if "actions" in data:
            actions = np.asarray(data["actions"])
            actions = actions[:, self.action_range[0]:self.action_range[1]]
            inputs["actions"] = transforms.pad_to_dim(actions, self.action_dim)
            
        if "actions_for_fast" in data:
            actions_for_fast = np.asarray(data["actions_for_fast"])
            actions_for_fast = actions_for_fast[:, self.action_range[0]:self.action_range[1]]
            inputs["actions_for_fast"] = transforms.pad_to_dim(actions_for_fast, self.action_dim)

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

