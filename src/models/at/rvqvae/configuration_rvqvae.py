from transformers import PretrainedConfig
from typing import Dict

class RvqvaeConfig(PretrainedConfig):
    model_type: str = "rvqvae"

    def __init__(
        self,
        chunk_size: int = 32,
        temp_down_rate: int = 8,

        # Shorter state and action vectors will be padded
        max_state_dim: int = 29,
        max_action_dim: int = 29,

        actions_dim: Dict = {"pos": 9, "rot": 18, "grip": 2},
        valid_actions: Dict = {
            'torso_xyz': [0, 3],
            'torso_so3': [3, 9],
            'left_arm_xyz': [9, 12],
            'left_arm_so3': [12, 18],
            'left_gripper': [18, 19],
            'right_arm_xyz': [19, 22],
            'right_arm_so3': [22, 28],
            'right_gripper': [28, 29]
        },
        base_dim: int = 256,
        latent_dim: int = 256,
        codebook_dim: int = 32,
        codebook_cls: int = 1024,
        num_res_layer: Dict = {"pos": 6, "rot": 2, "grip": 1},
        
        restart_step: int = 64,
        recent_step: int = 10,
        visual_step: int = 100,

        # scale
        scale: float = 1,
        rot_scale: float = 1, 

        # loss weight
        rec_loss_weight:float = 1.0,                                                               
        commit_loss_weight: float= 0.25,
        codebook_loss_weight: float = 0.,

        **kwargs
    ) -> None:

        self.chunk_size: int = chunk_size
        self.temp_down_rate: int = temp_down_rate
        self.max_state_dim: int = max_state_dim
        self.max_action_dim: int = max_action_dim
        self.actions_dim: Dict[str, int] = actions_dim
        self.valid_actions: Dict[str, list] = valid_actions
        self.base_dim: int = base_dim
        self.latent_dim: int = latent_dim
        self.codebook_dim: int = codebook_dim
        self.codebook_cls: int = codebook_cls
        self.num_res_layer: Dict[str, int] = num_res_layer
        self.restart_step: int = restart_step
        self.recent_step: int = recent_step
        self.visual_step: int =  visual_step
        self.rec_loss_weight: float = rec_loss_weight
        self.commit_loss_weight: float = commit_loss_weight
        self.codebook_loss_weight: float = codebook_loss_weight
        self.scale: float = scale
        self.rot_scale: float = rot_scale

        super().__init__(**kwargs)
