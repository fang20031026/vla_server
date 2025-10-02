import torch
from typing import Optional, List

class ExponentialMovingAverage:
    """
    EMA for trainable model parameters.
    - shadow = decay * shadow + (1 - decay) * param
    - store/copy_to/restore for safe eval & resume
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.9999, device: Optional[str] = None):
        self.decay = float(decay)
        self.device = torch.device(device) if device is not None else None

        # 仅记录可训练参数，保证与 shadow 一一对应
        self.params: List[torch.nn.Parameter] = [p for p in model.parameters() if p.requires_grad]

        # 初始化 shadow（与各参数 dtype 一致；可选择放到 self.device）
        self.shadow_params: List[torch.Tensor] = []
        for p in self.params:
            t = p.detach().clone()
            if self.device is not None:
                t = t.to(self.device)
            self.shadow_params.append(t)

        # 用于临时替换做评估
        self.collected_params: Optional[List[torch.Tensor]] = None

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        # 与 self.params 对齐遍历，避免错位
        for p, s in zip(self.params, self.shadow_params):
            pdata = p.detach()
            if self.device is not None:
                pdata = pdata.to(self.device)
            # s = decay * s + (1 - decay) * pdata
            s.mul_(self.decay).add_(pdata, alpha=1.0 - self.decay)
            # 也可以：s.add_(pdata - s, alpha=1.0 - self.decay)

    @torch.no_grad()
    def store(self, model: torch.nn.Module):
        # 备份当前模型参数（全部参数，恢复更安全）
        self.collected_params = [p.detach().clone() for p in model.parameters()]

    @torch.no_grad()
    def copy_to(self, model: torch.nn.Module):
        # 仅把 shadow 覆盖到可训练参数
        i = 0
        for p in model.parameters():
            if not p.requires_grad:
                continue
            s = self.shadow_params[i]
            i += 1
            p.data.copy_(s.data.to(device=p.device, dtype=p.dtype))

    @torch.no_grad()
    def restore(self, model: torch.nn.Module):
        if self.collected_params is None:
            return
        for p, cp in zip(model.parameters(), self.collected_params):
            p.data.copy_(cp.data.to(device=p.device, dtype=p.dtype))
        self.collected_params = None
