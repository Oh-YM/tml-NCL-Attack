import torch
import torch.nn.functional as F
import numpy as np
import random
from .base import BaseAttack

class BSR(BaseAttack):
    """
    BSR (Block Shuffle and Rotation) - CVPR 2024
    """
    def __init__(self, fusion, eps=16/255, alpha=1.6/255, steps=10, decay=1.0, 
                 num_scale=20, num_block=3, **kwargs):
        super().__init__(fusion, eps=eps, alpha=alpha, steps=steps, decay=decay)
        self.num_scale = num_scale
        self.num_block = num_block
        self.method = 'BSR'

    def get_length(self, length):
        rand = np.random.uniform(size=self.num_block)
        rand_norm = np.round(rand / rand.sum() * length).astype(np.int32)
        rand_norm[rand_norm.argmax()] += length - rand_norm.sum()
        return tuple(rand_norm)

    def shuffle_single_dim(self, x, dim):
        lengths = self.get_length(x.size(dim))
        x_strips = list(x.split(lengths, dim=dim))
        random.shuffle(x_strips)
        return x_strips

    def shuffle(self, x):
        dims = [2, 3]
        random.shuffle(dims)
        x_strips = self.shuffle_single_dim(x, dims[0])
        return torch.cat([torch.cat(self.shuffle_single_dim(x_strip, dim=dims[1]), dim=dims[1]) 
                        for x_strip in x_strips], dim=dims[0])

    def transform(self, x):
        return torch.cat([self.shuffle(x) for _ in range(self.num_scale)])

    # ★ Override: 모델별 Gradient 계산 시 변환 적용
    def get_grad_from_model(self, model, x, y):
        # 1. DPA Check
        backup = None
        if self.use_dpa: backup = self._augment_parameters(model)

        # 2. BSR Transform & Gradient
        x_curr = x.detach().clone(); x_curr.requires_grad = True
        
        # (N * num_scale, C, H, W)로 뻥튀기됨
        x_aug = self.transform(x_curr) 
        
        # Label도 맞춰서 뻥튀기
        y_rep = y.repeat(self.num_scale)
        
        output = model(x_aug)
        loss = F.cross_entropy(output, y_rep)
        
        grad = torch.autograd.grad(loss, x_curr)[0]

        # 3. DPA Restore
        if self.use_dpa: self._restore_parameters(model, backup)
            
        return grad

    def run(self, x, y):
        # BaseAttack의 로직과 동일하지만, get_aggregated_grad 내부에서 
        # 위에서 정의한 get_grad_from_model이 호출됨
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