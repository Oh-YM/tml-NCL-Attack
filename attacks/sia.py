import torch
import torch.nn.functional as F
import numpy as np
import random
from .base import BaseAttack

class SIA(BaseAttack):
    def __init__(self, fusion, eps=16/255, alpha=1.6/255, steps=10, decay=1.0, 
                 num_scale=20, num_block=3, **kwargs):
        super().__init__(fusion, eps=eps, alpha=alpha, steps=steps, decay=decay)
        self.num_scale = num_scale
        self.num_block = num_block
        self.op = [self.vertical_shift, self.horizontal_shift, self.vertical_flip, 
                   self.horizontal_flip, self.rotate180, self.scale_func, self.add_noise]
        self.method = 'SIA'

    # --- Ops ---
    def vertical_shift(self, x):
        _, _, w, _ = x.shape
        step = np.random.randint(low=0, high=w, dtype=np.int32)
        return x.roll(step, dims=2)
    def horizontal_shift(self, x):
        _, _, _, h = x.shape
        step = np.random.randint(low=0, high=h, dtype=np.int32)
        return x.roll(step, dims=3)
    def vertical_flip(self, x): return x.flip(dims=(2,))
    def horizontal_flip(self, x): return x.flip(dims=(3,))
    def rotate180(self, x): return x.rot90(k=2, dims=(2,3))
    def scale_func(self, x): return torch.rand(1).to(self.device)[0] * x
    def add_noise(self, x):
        return torch.clamp(x + torch.zeros_like(x).uniform_(-16/255, 16/255), 0, 1)

    def blocktransform(self, x):
        _, _, w, h = x.shape
        y_axis = [0,] + np.random.choice(list(range(1, h)), self.num_block-1, replace=False).tolist() + [h,]
        x_axis = [0,] + np.random.choice(list(range(1, w)), self.num_block-1, replace=False).tolist() + [w,]
        y_axis.sort(); x_axis.sort()
        
        x_copy = x.clone()
        for i, idx_x in enumerate(x_axis[1:]):
            for j, idx_y in enumerate(y_axis[1:]):
                chosen = np.random.randint(0, high=len(self.op), dtype=np.int32)
                # Apply op to the block
                block = x_copy[:, :, x_axis[i]:idx_x, y_axis[j]:idx_y]
                x_copy[:, :, x_axis[i]:idx_x, y_axis[j]:idx_y] = self.op[chosen](block)
        return x_copy

    def transform(self, x):
        return torch.cat([self.blocktransform(x) for _ in range(self.num_scale)])

    def get_grad_from_model(self, model, x, y):
        # 1. DPA
        backup = None
        if self.use_dpa: backup = self._augment_parameters(model)

        # 2. SIA Gradient
        x_curr = x.detach().clone(); x_curr.requires_grad = True
        x_aug = self.transform(x_curr)
        y_rep = y.repeat(self.num_scale)
        
        output = model(x_aug)
        loss = F.cross_entropy(output, y_rep)
        grad = torch.autograd.grad(loss, x_curr)[0]

        # 3. DPA Restore
        if self.use_dpa: self._restore_parameters(model, backup)
        return grad

    def run(self, x, y):
        # Standard Loop
        x_adv = x.clone().detach()
        momentum = torch.zeros_like(x)
        for _ in range(self.steps):
            grad = self.fusion.get_aggregated_grad(x_adv, y, self)
            grad = grad / (grad.abs().mean(dim=(1,2,3), keepdim=True) + 1e-12)
            momentum = self.decay * momentum + grad
            x_adv = x_adv + self.alpha * momentum.sign()
            x_adv = torch.clamp(x_adv, x - self.eps, x + self.eps)
            x_adv = torch.clamp(x_adv, 0, 1)
        return x_adv