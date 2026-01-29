import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .base import AttackBase

class WeightSelection(nn.Module):
    def __init__(self, num_models):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_models))
    def forward(self, x, index):
        return self.weight[index] * x

class SMER(AttackBase):
    def __init__(self, model, eps=8/255, alpha=2/255, steps=10, decay=1.0, **kwargs):
        # [중요] **kwargs 전달
        super().__init__(model, eps, alpha, steps, decay, **kwargs)
        self.models = self.model if isinstance(self.model, list) else [self.model]
        self.m = len(self.models)
        self.m_smer = self.m * 4

    def forward(self, x, y):
        x = x.clone().detach().to(self.device)
        y = y.clone().detach().to(self.device)
        x_adv = x.clone().detach()
        momentum = torch.zeros_like(x)
        
        weight_module = WeightSelection(self.m).to(self.device)
        optimizer = torch.optim.SGD(weight_module.parameters(), lr=2e-2, weight_decay=2e-3)

        for _ in range(self.steps):
            x_inner = x_adv.clone().detach()
            grad_inner = torch.zeros_like(x)
            noise_last = torch.zeros_like(x)
            
            options = []
            if self.m > 0:
                for _ in range(int(np.ceil(self.m_smer / self.m))):
                    opts = list(range(self.m)); np.random.shuffle(opts); options.extend(opts)
            else: options = [0] * self.m_smer

            for j in range(self.m_smer):
                idx = options[j]
                model = self.models[idx]
                x_inner.requires_grad = True
                
                # [자동 DI 적용]
                x_in = self.apply_transforms(x_inner)
                
                out = weight_module(model(x_in), idx)
                loss_inner = F.cross_entropy(out, y)
                noise = torch.autograd.grad(loss_inner, x_inner)[0]
                x_inner.requires_grad = False

                # Weight Update
                group_logits = 0
                for m_idx, m_model in enumerate(self.models):
                    with torch.no_grad():
                         # 여기서도 apply_transforms 적용 권장되나 원본 유지 차원에서 생략 가능
                         # 하지만 일관성을 위해 적용:
                         l = m_model(self.apply_transforms(x_inner))
                    group_logits += weight_module(l, m_idx) / self.m
                
                outer_loss = -torch.log(F.cross_entropy(group_logits, y) + 1e-10)
                optimizer.zero_grad(); outer_loss.backward(); optimizer.step()

                mean_abs = torch.mean(torch.abs(noise), dim=(1,2,3), keepdim=True) + 1e-12
                grad_inner += noise / mean_abs
                x_inner = torch.clamp(x_inner + self.alpha * grad_inner.sign(), 0, 1)
                x_inner = torch.clamp(x + torch.clamp(x_inner - x, -self.eps, self.eps), 0, 1)
                noise_last = grad_inner.clone()

            mean_abs_outer = torch.mean(torch.abs(noise_last), dim=(1,2,3), keepdim=True) + 1e-12
            momentum = self.decay * momentum + (noise_last / mean_abs_outer)
            x_adv = x_adv + self.alpha * momentum.sign()
            x_adv = torch.clamp(x + torch.clamp(x_adv - x, -self.eps, self.eps), 0, 1)

        return x_adv