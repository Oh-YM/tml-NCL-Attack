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
    def __init__(self, model, eps=8/255, alpha=2/255, steps=10, decay=1.0, use_di=False, **kwargs):
        super().__init__(model, eps, alpha, steps, decay)
        self.models = self.model if isinstance(self.model, list) else [self.model]
        self.m = len(self.models)
        self.m_smer = self.m * 4
        self.use_di = use_di  # DI 옵션 추가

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
                    opts = list(range(self.m))
                    np.random.shuffle(opts)
                    options.extend(opts)
            else:
                options = [0] * self.m_smer

            # --- SMER Inner Loop ---
            for j in range(self.m_smer):
                model_idx = options[j]
                model = self.models[model_idx]
                
                x_inner.requires_grad = True
                
                # [DI 적용 여부 확인]
                x_in = self.apply_transforms(x_inner) if self.use_di else x_inner
                
                out_logits = model(x_in)
                out_weighted = weight_module(out_logits, model_idx)
                loss_inner = F.cross_entropy(out_weighted, y)
                
                noise_im_inner = torch.autograd.grad(loss_inner, x_inner)[0]
                x_inner.requires_grad = False

                # Weight Update (Skip details for brevity, kept strictly same as before)
                group_logits = 0
                for m_idx, m_model in enumerate(self.models):
                    with torch.no_grad():
                         logits = m_model(x_inner) 
                    weighted_logits = weight_module(logits, m_idx)
                    group_logits += weighted_logits / self.m
                
                loss_group = F.cross_entropy(group_logits, y)
                outer_loss = -torch.log(loss_group + 1e-10) 
                
                optimizer.zero_grad()
                outer_loss.backward()
                optimizer.step()

                mean_abs = torch.mean(torch.abs(noise_im_inner), dim=(1,2,3), keepdim=True) + 1e-12
                noise_norm = noise_im_inner / mean_abs
                grad_inner = grad_inner + noise_norm
                
                x_inner = x_inner + self.alpha * grad_inner.sign()
                x_inner = torch.clamp(x_inner, x - self.eps, x + self.eps)
                x_inner = torch.clamp(x_inner, 0, 1)
                
                noise_last = grad_inner.clone()

            # --- Outer Update ---
            mean_abs_outer = torch.mean(torch.abs(noise_last), dim=(1,2,3), keepdim=True) + 1e-12
            final_grad = noise_last / mean_abs_outer
            
            # [Momentum 제어] I-FGSM이면 decay=0이므로 모멘텀 없이 그라디언트만 사용됨
            momentum = self.decay * momentum + final_grad
            
            x_adv = x_adv + self.alpha * momentum.sign()
            x_adv = torch.clamp(x_adv, x - self.eps, x + self.eps)
            x_adv = torch.clamp(x_adv, 0, 1)

        return x_adv