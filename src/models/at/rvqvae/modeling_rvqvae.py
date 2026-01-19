
import math
import numpy as np
from typing import Tuple, List, Union

import torch
from torch import Tensor, nn
import torch.nn.functional as F 
import torch.distributed as dist

from accelerate import Accelerator
from transformers import PreTrainedModel

from .configuration_rvqvae import RvqvaeConfig

def rot6d_to_mat(rot6d: Tensor, scale: float = 10) -> Tensor:
    rot6d = rot6d * scale

    a1, a2 = rot6d[..., :3], rot6d[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - torch.sum(b1 * a2, dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    R = torch.stack((b1, b2, b3), dim=-1)
    return R

def geodesic_loss(R_pred: Tensor, R_target: Tensor, eps: float = 1e-6, normalize: bool = True) -> Tensor:

    R_pred = R_pred.float()
    R_target = R_target.float()

    # Compute relative rotation R_err = R_pred^T @ R_target
    R_err = torch.matmul(torch.transpose(R_pred, -2, -1), R_target)

    # Compute trace of R_err
    trace = torch.diagonal(R_err, dim1=-2, dim2=-1).sum(-1)  # (B,)

    cos_theta = (trace - 1) / 2                              # Compute geodesic distance using arccos((trace - 1) / 2)
    cos_theta = torch.clamp(cos_theta, -1.0 + eps, 1.0 - eps)    # Clamp to avoid numerical issues: valid range for acos is [-1, 1]
    loss = torch.acos(cos_theta)  # (B,)
    
    # Normalize
    if normalize:
        loss = loss / torch.pi  # Normalize to [0, 1]

    return loss.mean()


def Normalize(channels, num_groups=1, eps=1e-6, affine=True) -> nn.GroupNorm:
    return nn.GroupNorm(num_channels=channels, num_groups=num_groups, eps=eps, affine=affine) 


# =================================================== block ========================================================
class Upsample1D(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.conv_transpose = nn.ConvTranspose1d(in_channels, in_channels, kernel_size=3, stride=2, padding=1, output_padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv_transpose(x)


class Downsample1D(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(in_channels, in_channels, kernel_size=3, stride=2) 

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.pad(x, pad=(0, 1), mode='constant', value=0.)) 


class ConvBlock1D(nn.Module):
    def __init__(self, in_channels: int, num_groups: int, out_channels: int) -> None:
        super().__init__()
        # init
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # layer1
        self.norm1 = Normalize(channels=in_channels, num_groups=num_groups)
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1) # only on time-dimension
        
        # layer2
        self.norm2 = Normalize(channels=out_channels, num_groups=num_groups) 
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1) # only on time-dimension

        self.act = nn.SiLU(inplace=True)
        
        # residual
        self.shortcut = nn.Identity()
        if self.in_channels != self.out_channels:
            self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        
    def forward(self, x: Tensor) -> Tensor:
        h = self.conv1(self.act(self.norm1(x))) 
        h = self.conv2(self.act(self.norm2(h))) 
        return self.shortcut(x) + h


# ==================================================== model =========================================================
class Encoder(nn.Module):
    def __init__(self,  action_dim: int, base_dim:int, latent_dim:int, temp_down_rate: int = 8) -> None:   
        super().__init__()
        n = int(math.log2(temp_down_rate))

        chs = [base_dim * (2 ** i) for i in range(0, n + 1)]

        downs = []
        for i in range(n):
            downs.append(nn.Sequential(
                ConvBlock1D(chs[i], 1, chs[i + 1]),
                Downsample1D(chs[i + 1]),
                ConvBlock1D(chs[i + 1], 1, chs[i + 1])
            ))
        self.downs = nn.ModuleList(downs)

        self.conv_in = nn.Conv1d(action_dim, base_dim, 3, 1, 1)
        self.norm_out  = Normalize(chs[-1], 1)
        self.conv_out  = nn.Conv1d(chs[-1], latent_dim, 3, 1, 1)

    def forward(self, actions: Tensor) -> Tensor:
        h = self.conv_in(actions)
        for down in self.downs:
            h = down(h)
        return self.conv_out(F.silu(self.norm_out(h), inplace=True))


class Decoder(nn.Module):
    def __init__(self, action_dim: int, base_dim: int, latent_dim: int, temp_down_rate: int = 8) -> None:
        super().__init__()
        n = int(math.log2(temp_down_rate))

        chs = [base_dim * (2 ** i) for i in range(n, -1, -1)]

        ups = []
        for i in range(len(chs) - 1):          
            ups.append(nn.Sequential(
                ConvBlock1D(in_channels=chs[i], num_groups=1, out_channels=chs[i]),
                Upsample1D(chs[i]),
                ConvBlock1D(in_channels=chs[i], num_groups=1, out_channels=chs[i + 1])
        ))
        self.ups = nn.ModuleList(ups)

        self.conv_in = nn.Conv1d(latent_dim, chs[0], 3, 1, 1)
        self.norm_in = Normalize(latent_dim, 1)
        self.conv_out = nn.Conv1d(chs[-1], action_dim, 3, 1, 1)

    def forward(self, z: Tensor) -> Tensor:
        h = self.conv_in(F.silu(self.norm_in(z), inplace=True))
        for up in self.ups:
            h = up(h)
        return self.conv_out(h)          # [B,in_channels,T]

# ==================================================== vq ============================================================
class VectorQuantizer(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        codebook_dim: int,
        codebook_cls: int, 
        model_name: str,  
        commitment_cost: float = 0.25,
        codebook_cost: float = 0.0,
        restart_step: int = 64,
        recent_step: int = 10,
        ema_decay: float = 0.99, 
        scale: float = 1
    ) -> None:

        super().__init__()
        self.model_name = model_name
        self.latent_dim = latent_dim
        self.codebook_dim = codebook_dim
        self.codebook_cls = codebook_cls
        self.commitment_cost = commitment_cost
        self.codebook_cost = codebook_cost
        self.scale = scale
        
        # Factorized codes trick
        self.in_proj = nn.Linear(latent_dim, codebook_dim)
        self.out_proj = nn.Linear(codebook_dim, latent_dim)

        # Initialize embeddings
        self.codebook = nn.Embedding(codebook_cls, codebook_dim)
        
        # EMA variables
        self.codebook_init = False
        
        self.register_buffer('ema_decay', torch.ones(codebook_cls) * ema_decay)
        self.register_buffer('ema_w', self.codebook.weight.clone())
        self.register_buffer('ema_cluster_size', torch.zeros(codebook_cls))
        
        # Track dead entries and restart
        self.restart_period = restart_step
        self.restart_count = 0

        self.window_size = recent_step
        self.win_pos = 0
        
        self.register_buffer('entry_hits',
            torch.zeros(self.restart_period, codebook_cls, dtype=torch.int32)
        )

        self.register_buffer('recent_hits',
            torch.zeros(self.window_size, codebook_cls, dtype=torch.int32)
        )

        self.accelerator = None

  
    def get_codebook_use_ratio(self) -> tuple:
        ratio = self.entry_hits.sum(0) > 0
        used = self.recent_hits.sum(0) > 0
        return ratio.sum().item() / self.codebook_cls, used.sum().item() / self.codebook_cls

    
    @torch.no_grad()
    def update_entry_hits(self, cluster_size: Tensor) -> None:
        self.entry_hits[self.restart_count] = cluster_size
        self.restart_count += 1

    @torch.no_grad()    
    def update_recent_hits(self, encodings: Tensor) -> None:
        hit = (encodings.sum(0) > 0)           # Which codebook vectors were used in the current batch, [num_embeddings]
        self.recent_hits[self.win_pos] = hit
        self.win_pos = (self.win_pos + 1) % self.window_size


    @torch.no_grad()
    def init_codebook(self, z: Tensor, indices_init=None) -> None:
        if self.accelerator is None:
            self.accelerator = Accelerator()   

        if indices_init is None:
            indices_init = torch.arange(self.codebook_cls, device=z.device)
        init_size = indices_init.shape[0]

        all_z = self.accelerator.gather(z) if self.accelerator.num_processes > 1 else z

        # Synchronize random seed to ensure consistency across all processes
        generator = torch.Generator(device=z.device).manual_seed(42)
        random_indices = torch.randperm(all_z.shape[0], generator=generator, device=z.device)
    
        # If the number of samples is insufficient, fall back: randomly select a subset of codebook rows
        if all_z.shape[0] < init_size:
            shuffle_indices = torch.randperm(init_size, generator=generator, device=z.device)
            indices_init = indices_init[shuffle_indices]
            init_size = all_z.shape[0]
            indices_init = indices_init[:init_size]

        random_indices = random_indices[:init_size]

        # copy to codebook
        self.codebook.weight.index_copy_(
            0,
            indices_init.to(device=self.codebook.weight.device),
            all_z[random_indices].to(dtype=self.codebook.weight.dtype) 
        )

        return indices_init

    
    @torch.no_grad()
    def update_codebook(self, z: Tensor, encodings: Tensor, restart_indices: Tensor) -> None:
        if self.accelerator is None:
            self.accelerator = Accelerator()   

        # Locally calculate some results
        local_cluster_size = torch.sum(encodings, 0)
        local_ema_w = torch.matmul(encodings.t(), z)

        if self.accelerator.num_processes > 1:
            dist.all_reduce(local_cluster_size, op=dist.ReduceOp.SUM)
            dist.all_reduce(local_ema_w, op=dist.ReduceOp.SUM)

            new_cluster_size = local_cluster_size.clone()
            new_ema_w        = local_ema_w.clone()

        else:
            new_cluster_size = local_cluster_size.clone()
            new_ema_w        = local_ema_w.clone()

        # set restart indices, no ema
        ema_decay = self.ema_decay.clone()
        if restart_indices is not None:
            ema_decay[restart_indices] = 0.

        # Update cluster size
        update_cluster_size = ema_decay * self.ema_cluster_size + (1 - ema_decay) * new_cluster_size
        self.ema_cluster_size.copy_(update_cluster_size)

        # Update weights
        update_w = ema_decay[:, None] * self.ema_w + (1 - ema_decay[:, None]) * new_ema_w
        self.ema_w.copy_(update_w)

        # Normalize cluster weights
        n = torch.sum(self.ema_cluster_size)
        smoothed_cluster_size = (self.ema_cluster_size + 1e-5) / (n + self.codebook_cls * 1e-5) * n
        
        update_codebook = ema_decay[:, None] * self.ema_w / smoothed_cluster_size.unsqueeze(1) + (1 - ema_decay[:, None]) * self.codebook.weight.clone()
        self.codebook.weight.copy_(update_codebook)

        # Update entry hits
        self.update_entry_hits(new_cluster_size)      # Update entry hits and encoder buffer
        self.update_recent_hits(encodings)                         # updata current used buffer

    def forward(self, z: Tensor) -> tuple[Tensor, dict]:
        z = self.in_proj(z) * self.scale   # [B, Z]  * 10
        
        # Initialize CodeBook
        restart_indices = None
        if self.training:
            if not self.codebook_init:
                self.init_codebook(z)
                self.codebook_init = True
            elif self.restart_count >= self.restart_period:
                indices_init = self.entry_hits.sum(0) == 0
                indices_init = torch.where(indices_init)[0]
                restart_indices = self.init_codebook(z, indices_init)
                self.restart_count = 0

        # Get token ids
        z_normalized = F.normalize(z)
        weight_normalized = F.normalize(self.codebook.weight)
        
        # Calculate euclidean distances
        distances = (
            torch.sum(z_normalized**2, 1, keepdim=True) + 
            - 2 * torch.matmul(z_normalized, weight_normalized.t()) \
            + torch.sum(weight_normalized**2, 1)   
        )

        token_ids = torch.argmin(distances, dim=1)           # [B,]
        
        # Convert indices to one-hot encodings
        onehot_token_ids = F.one_hot(token_ids, self.codebook_cls).to(dtype=z.dtype)       # [B, Z]

        # Quantize
        z_q = F.embedding(token_ids, self.codebook.weight)  # [B, C]

        # EMA update
        if self.training:
            self.update_codebook(z, onehot_token_ids, restart_indices)
        
        # Calculate loss
        commitment_loss = F.mse_loss(z, z_q.detach())     # Commitment loss [B, C]
        codebook_loss = F.mse_loss(z_q, z.detach())     # Codebook loss  [B, C]
        loss = codebook_loss * self.codebook_cost + commitment_loss * self.commitment_cost

        # Straight-through estimator
        z_q = z + (z_q - z).detach()
        z_q = self.out_proj(z_q) / self.scale # [B, C]
        
        loss_dict = {
            'vq': loss,
            'commitment': commitment_loss,
            'codebook': codebook_loss,
        }

        return z_q, loss_dict  
    

    # ==================================================== infer ====================================================
    def encode(self, z_e):
        z_e = self.in_proj(z_e) * self.scale 
        
        z_e_normalized = F.normalize(z_e)
        weight_normalized = F.normalize(self.codebook.weight)
        
        # Calculate euclidean distances
        distances = (
            torch.sum(z_e_normalized**2, 1, keepdim=True) + 
            - 2 * torch.matmul(z_e_normalized, weight_normalized.t()) \
            + torch.sum(weight_normalized**2, 1)   
        )
        
        return torch.argmin(distances, dim=1)
    
    def decode(self, token_ids: Tensor) -> Tensor:
        z_q = F.embedding(token_ids, self.codebook.weight)  # [B, C]

        return self.out_proj(z_q) / self.scale


# =================================================== rvq =============================================================
class ResidualVectorQuantizer(nn.Module):
    def __init__(
        self,
        codebook_cls: int, 
        codebook_dim: int,
        latent_dim: int,
        num_res_layer: int,
        model_name: str,
        scale: float = 1,
        commitment_cost: float = 0.25, 
        codebook_cost: float = 0., 
        restart_step: float = 64,
        recent_step: int = 10,
    ) -> None:
        super().__init__()
        self.quantizers = nn.ModuleList([
            VectorQuantizer(
                latent_dim=latent_dim,
                codebook_dim=codebook_dim, 
                codebook_cls=codebook_cls, 
                commitment_cost=commitment_cost,
                codebook_cost=codebook_cost,
                restart_step=restart_step,
                recent_step=recent_step,
                scale=scale,
                model_name=f"{model_name}_{i}"
            )
            for i in range(num_res_layer)
        ])
    
    def get_codebook_use_ratio(self) -> tuple[list, list]:
        e_list, r_list = [], []
        for q in self.quantizers:
            e, r = q.get_codebook_use_ratio()
            e_list.append(e)
            r_list.append(r)
    
        return e_list, r_list
   

    def forward(self, z: Tensor) -> tuple[Tensor, dict[str, int]]:

        z_q = 0
        residual = z
        loss_dict = {
            'vq': 0,
            'commitment': 0,
            'codebook': 0,
        }

        for quantizer in self.quantizers:
            z_q_i, loss_dict_i = quantizer(residual)

            z_q = z_q + z_q_i
            residual = residual - z_q_i
            
            # Aggregate losses
            loss_dict['vq'] += loss_dict_i['vq']
            loss_dict['commitment'] += loss_dict_i['commitment']
            loss_dict['codebook'] += loss_dict_i['codebook']

        return z_q, loss_dict  
    
    # ================================================== infer =================================================
    def encode(self, z: Tensor) -> Tensor:
        residual = z
        token_ids_all = []
        
        for quantizer in self.quantizers:
            token_ids = quantizer.encode(residual)
            residual = residual - quantizer.decode(token_ids)
            
            token_ids_all.append(token_ids)
        
        return torch.stack(token_ids_all, dim=-1)
    
    def decode(self, token_ids: Tensor) -> Tensor:

        z_q = 0.0
        for i, quantizer in enumerate(self.quantizers):
            z_q += quantizer.decode(token_ids[:, i])
        
        return z_q


# =================================================== vae =============================================================
class ResidualVQVAE(nn.Module):
    def __init__(
        self, 
        action_dim: int,
        base_dim: int,
        latent_dim: int,
        codebook_dim: int,
        codebook_cls: int,          
        num_res_layer: int,
        scale: float,
        temp_down_rate: int,
        model_name: str,
        restart_step: int = 64,
        recent_step: int = 10,  
        commitment_cost: float = 0.25,
        codebook_cost: float = 0.0,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.num_res_layer = num_res_layer
        self.model_name = model_name

        # Encoder
        self.encoder = Encoder(
            action_dim=action_dim,
            base_dim=base_dim,
            latent_dim=latent_dim,
            temp_down_rate=temp_down_rate
        )

        # Decoder
        self.decoder = Decoder(
            action_dim=action_dim,
            base_dim=base_dim,
            latent_dim=latent_dim,
            temp_down_rate=temp_down_rate
        )
        
        # Vector quantization layer
        self.rvq = ResidualVectorQuantizer(
            latent_dim=latent_dim,
            codebook_dim=codebook_dim, 
            codebook_cls=codebook_cls, 
            num_res_layer=num_res_layer,
            scale=scale,
            commitment_cost=commitment_cost,
            codebook_cost=codebook_cost,
            restart_step=restart_step,
            recent_step=recent_step,
            model_name=model_name,
        )
        
    # ======================== infer ============================
    @torch.no_grad()
    def encode(self, actions: Tensor) -> Tensor:
        # Encoding
        z = self.encoder(actions.permute(0, 2, 1))     # (B, T, D) -> (B, D, T) -> (B, C, T/8)
        z = z.permute(0, 2, 1).reshape(-1, self.latent_dim)      # (B, C, T/8) -> (B, T/8, C) -> (B*T/8, C)
        
        # Quantization
        token_ids = self.rvq.encode(z)
        
        return token_ids.reshape(actions.shape[0], -1) # (B, T/8*N)
    
    @torch.no_grad()
    def decode(self, token_ids) -> Tensor:

        B = token_ids.shape[0]
        N = self.num_res_layer
        
        # Decode
        token_ids = token_ids.reshape(B, -1, N).reshape(-1, N)          # (B, T/8*N) -> (B, T/8, N) -> (B*T/8, N)
        z_q = self.rvq.decode(token_ids)
        z_q = z_q.reshape(B, -1, self.latent_dim).permute(0, 2, 1)       # (B*T/8, C) -> (B, T/8, C) -> (B, C, T/8)
        
        actions = self.decoder(z_q).permute(0, 2, 1)      # (B, C, T/8) -> (B, D, T) -> (B, T, D)
        
        return actions
    
    # ========================== train ==========================
    def forward(self, actions: Tensor) -> tuple[Tensor, dict]:
        # Encode
        z = self.encoder(actions.permute(0, 2, 1))         # (B, T, D) -> (B, D, T) -> (B, C, DT)
        z = z.permute(0, 2, 1).reshape(-1, self.latent_dim)           # (B, C, DT) -> (B, DT, C) -> (B * DT, C)

        # Quantization
        z_q, loss_dict = self.rvq(z)
        
        # Decoding
        z_q = z_q.reshape(actions.shape[0], -1, self.latent_dim).permute(0, 2, 1)     # (B * DT, C) -> (B, DT, C) -> (B, C, DT)
        rec_actions = self.decoder(z_q).permute(0, 2, 1)               # (B, C, DT) -> (B, D, T) -> (B, T, D)
        
        return rec_actions, loss_dict  

    
class RvqvaeModel(PreTrainedModel):
    config_class =  RvqvaeConfig
    name: str = "rvqvae"

    def __init__(self, config: RvqvaeConfig) -> None:
        super().__init__(config)
        self.config = config

        self.chunk_size = config.chunk_size
        self.action_dim = config.max_action_dim
        self.rot_scale = config.rot_scale

        self.pos_rvqvae,  self.pos_token_len  = self._build_rvqvae('pos')   
        self.rot_rvqvae,  self.rot_token_len  = self._build_rvqvae('rot')  
        self.grip_rvqvae, self.grip_token_len = self._build_rvqvae('grip')  

        self.actions_idx = {}
        for key in self.config.valid_actions.keys():
            self.actions_idx[key] = slice(self.config.valid_actions[key][0], self.config.valid_actions[key][1])
                
        self._token_len = self.pos_token_len + self.rot_token_len + self.grip_token_len  

        self.step = 0
        self.visual_step = self.config.visual_step

    def _build_rvqvae(self, key: str) -> tuple[ResidualVQVAE, int]:
        rvq = ResidualVQVAE(
            action_dim=self.config.actions_dim[key],
            base_dim=self.config.base_dim,
            latent_dim=self.config.latent_dim,
            codebook_dim=self.config.codebook_dim,
            codebook_cls=self.config.codebook_cls,
            scale=self.config.scale,
            num_res_layer=self.config.num_res_layer[key],
            restart_step=self.config.restart_step,
            recent_step=self.config.recent_step,
            commitment_cost=self.config.commit_loss_weight,
            codebook_cost=self.config.codebook_loss_weight,
            model_name=key,
            temp_down_rate=self.config.temp_down_rate,
        )

        token_len: int = self.chunk_size // self.config.temp_down_rate * self.config.num_res_layer[key]
      
        return rvq, token_len

    def select_act_dim(self, actions: Tensor, act_type: str) -> Tensor:
        if act_type == "pos":
            return torch.cat([
                actions[..., self.actions_idx['torso_xyz']], 
                actions[..., self.actions_idx['left_arm_xyz']], 
                actions[..., self.actions_idx['right_arm_xyz']]
            ], dim=-1)

        elif act_type == "rot":
            return torch.cat([
                actions[..., self.actions_idx['torso_so3']], 
                actions[..., self.actions_idx['left_arm_so3']], 
                actions[..., self.actions_idx['right_arm_so3']]
            ], dim=-1)

        elif act_type == "grip":         
            return torch.cat([
                actions[..., self.actions_idx['left_gripper']],
                actions[..., self.actions_idx['right_gripper']],
            ], dim=-1)
  
        else:
            raise ValueError(f"Unknown action type: {act_type}")

    def apply_act_dim(self, final_x, x, act_type):
        if act_type == "pos":
            final_x[..., self.actions_idx['torso_xyz']] = x[..., 0:3]
            final_x[..., self.actions_idx['left_arm_xyz']] = x[..., 3:6]
            final_x[..., self.actions_idx['right_arm_xyz']] = x[..., 6:9]
        elif act_type == "rot":
            final_x[..., self.actions_idx['torso_so3']] = self.norm_reshape(x[..., 0:6])
            final_x[..., self.actions_idx['left_arm_so3']] = self.norm_reshape(x[..., 6:12])
            final_x[..., self.actions_idx['right_arm_so3']] = self.norm_reshape(x[..., 12:18])
        elif act_type == "grip":
            final_x[..., self.actions_idx['left_gripper']] = x[..., 0:1]
            final_x[..., self.actions_idx['right_gripper']] = x[..., 1:2]
        else:
            raise ValueError(f"Unknown action type: {act_type}")

        return final_x
    

    @staticmethod
    def norm_reshape(rot6d):
        a1, a2 = rot6d[..., :3], rot6d[..., 3:]
        b1 = F.normalize(a1, dim=-1)
        b2 = a2 - torch.sum(b1 * a2, dim=-1, keepdim=True) * b1
        b2 = F.normalize(b2, dim=-1)
        
        R = torch.cat((b1, b2), dim=-1)
        
        return R

    
    def get_codebook_use_ratio(self, nd: int = 2) -> None:
        p_all, p_current = self.pos_rvqvae.rvq.get_codebook_use_ratio()
        r_all, r_current = self.rot_rvqvae.rvq.get_codebook_use_ratio()
        g_all, g_current = self.grip_rvqvae.rvq.get_codebook_use_ratio()

        p_all = np.array(p_all) * 100
        r_all = np.array(r_all) * 100
        g_all = np.array(g_all) * 100

        p_current = np.array(p_current) * 100
        r_current = np.array(r_current) * 100
        g_current = np.array(g_current) * 100


        print('============ codebook utilization ===============')
        print(f'recent step:  {self.config.recent_step:<6} | restart step: {self.config.restart_step:<6}')
        print(f'[pos]  mean: {round(p_current.mean(), nd):<6}% | {round(p_all.mean(), nd):<6}%')
        for i, (pc, pa) in enumerate(zip(p_current, p_all)):
            print(f'    layer_{i}: {round(pc, nd):<6}% | {round(pa, nd):<6}%')

        print(f'[rot]  mean: {round(r_current.mean(), nd):<6}% | {round(r_all.mean(), nd):<6}%')
        for i, (rc, ra) in enumerate(zip(r_current, r_all)):
            print(f'    layer_{i}: {round(rc, nd):<6}% | {round(ra, nd):<6}%')

        print(f'[grip] mean: {round(g_current.mean(), nd):<6}% | {round(g_all.mean(), nd):<6}%')
        for i, (gc, ga) in enumerate(zip(g_current, g_all)):
            print(f'    layer_{i}: {round(gc, nd):<6}% | {round(ga, nd):<6}%')
        print("================================================")


    def compute_loss(self, actions: Tensor, act_type: str = 'pos'):
        if act_type == "pos":
            rec_actions, loss_dict = self.pos_rvqvae(actions)
            
            rec_loss = F.mse_loss(rec_actions, actions)
        
        elif act_type == "rot":
            rec_actions, loss_dict = self.rot_rvqvae(actions)
            
            # Convert x and x_recon to rotation matrices
            torso = rot6d_to_mat(actions[..., :6])
            left = rot6d_to_mat(actions[..., 6:12])
            right = rot6d_to_mat(actions[..., 12:])
            rec_torso = rot6d_to_mat(rec_actions[..., :6], self.rot_scale)
            rec_left = rot6d_to_mat(rec_actions[..., 6:12], self.rot_scale)
            rec_right = rot6d_to_mat(rec_actions[..., 12:], self.rot_scale)
            
            # Compute geodesic loss
            rec_loss = (
                geodesic_loss(rec_torso, torso) + 
                geodesic_loss(rec_left, left) + 
                geodesic_loss(rec_right, right)
            ) / 3
        
        elif act_type == "grip":
            rec_actions, loss_dict = self.grip_rvqvae(actions)
            rec_loss = F.mse_loss(rec_actions, actions)
        
        else:
            raise NotImplementedError(f"Unknown act_type: {act_type}")

    
        # Total loss
        total_loss = rec_loss + loss_dict['vq']
        
        # Return total loss and individual loss components
        loss_dict = {
            'total': total_loss,
            'recon': rec_loss,
            **loss_dict
        }

        return total_loss, loss_dict


    def forward(self, actions: Tensor) -> tuple[Tensor, dict]:
        pos = self.select_act_dim(actions, "pos")
        rot = self.select_act_dim(actions, "rot")
        grip = self.select_act_dim(actions, "grip")

        total_loss_pos, loss_pos = self.compute_loss(pos, act_type="pos")
        total_loss_rot, loss_rot = self.compute_loss(rot, act_type="rot")
        total_loss_grip, loss_grip = self.compute_loss(grip, act_type="grip")

        total_loss = total_loss_pos + total_loss_rot + total_loss_grip

        loss_dict = {
            "vq_loss": (loss_pos["vq"] + loss_rot["vq"] + loss_grip["vq"]).item(),
            "rec_loss": (loss_pos["recon"] + loss_rot["recon"] + loss_grip["recon"]).item(),
            "total_loss": total_loss.item(),
        }           

        if self.step % self.visual_step == 0: 
            self.get_codebook_use_ratio()
            print(loss_dict)
        
        self.step += 1

        return total_loss, loss_dict

    # ======================================== infer===================================
    @torch.no_grad()
    def encode(self, actions: Tensor)-> Tensor:
        pos = self.select_act_dim(actions, "pos")
        rot = self.select_act_dim(actions, "rot")
        grip = self.select_act_dim(actions, "grip")

        pos_ids = self.pos_rvqvae.encode(pos)
        rot_ids = self.rot_rvqvae.encode(rot)
        grip_ids = self.grip_rvqvae.encode(grip)
        
        return torch.cat([pos_ids, rot_ids, grip_ids], dim=-1)
    

    @torch.no_grad()
    def decode(self, token_ids: Tensor) -> Tensor:
        pos_ids = token_ids[..., :self.pos_token_len]
        rot_ids = token_ids[..., self.pos_token_len:self.pos_token_len + self.rot_token_len]
        grip_ids = token_ids[..., self.pos_token_len + self.rot_token_len:]
        
        pos_recon = self.pos_rvqvae.decode(pos_ids)
        rot_recon = self.rot_rvqvae.decode(rot_ids)
        grip_recon = self.grip_rvqvae.decode(grip_ids)
        
        actions = torch.zeros(
            token_ids.shape[0], 
            self.chunk_size, 
            self.action_dim,
            device=token_ids.device
        )
        actions = self.apply_act_dim(actions, pos_recon, "pos")
        actions = self.apply_act_dim(actions, rot_recon, "rot")
        actions = self.apply_act_dim(actions, grip_recon, "grip")
        
        return actions
