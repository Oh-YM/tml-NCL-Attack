import torch
import torch.nn.functional as F
import numpy as np
from .base import AttackBase

class SVRE(AttackBase):
    def __init__(self, model, eps=8/255, alpha=2/255, steps=10, decay=1.0, m_svrg=16, use_di=False, **kwargs):
        super().__init__(model, eps, alpha, steps, decay)
        self.m_svrg = m_svrg
        self.models = self.model if isinstance(self.model, list) else [self.model]
        self.use_di = use_di

    def forward(self, x, y):
        x = x.clone().detach().to(self.device)
        y = y.clone().detach().to(self.device)
        
        momentum_outer = torch.zeros_like(x)
        x_adv = x.clone().detach()

        for t in range(self.steps):
            # 1. Snapshot
            x_adv.requires_grad = True
            # [DI 적용]
            x_in_snap = self.apply_transforms(x_adv) if self.use_di else x_adv
            logits_list = [m(x_in_snap) for m in self.models]
            ensemble_logits = torch.mean(torch.stack(logits_list), dim=0)
            loss_full = F.cross_entropy(ensemble_logits, y)
            grad_full = torch.autograd.grad(loss_full, x_adv)[0].detach()
            x_adv.requires_grad = False
            
            x_inner = x_adv.clone().detach()
            momentum_inner = torch.zeros_like(x)
            final_inner_grad = torch.zeros_like(x)

            for j in range(self.m_svrg):
                idx = np.random.randint(len(self.models))
                model_curr = self.models[idx]
                
                # a) Gradient at x_inner
                x_inner.requires_grad = True
                x_in_inner = self.apply_transforms(x_inner) if self.use_di else x_inner
                out_inner = model_curr(x_in_inner)
                loss_inner = F.cross_entropy(out_inner, y)
                g_inner = torch.autograd.grad(loss_inner, x_inner)[0].detach()
                x_inner.requires_grad = False
                
                # b) Gradient at Snapshot (recalc)
                with torch.enable_grad():
                    temp_x = x_adv.detach().clone(); temp_x.requires_grad = True
                    temp_in = self.apply_transforms(temp_x) if self.use_di else temp_x
                    out_snap = model_curr(temp_in)
                    g_snap = torch.autograd.grad(F.cross_entropy(out_snap, y), temp_x)[0].detach()
                
                noise = g_inner - g_snap + grad_full
                mean_abs = torch.mean(torch.abs(noise), dim=(1,2,3), keepdim=True) + 1e-12
                noise = noise / mean_abs
                
                # Inner Momentum (decay가 0이면 모멘텀 없음 = SVRG 기본형에 가까워짐)
                momentum_inner = self.decay * momentum_inner + noise
                
                x_inner = x_inner + self.alpha * momentum_inner.sign()
                x_inner = torch.clamp(x_inner, x - self.eps, x + self.eps)
                x_inner = torch.clamp(x_inner, 0, 1)
                final_inner_grad = momentum_inner.clone()

            noise_outer = final_inner_grad
            mean_abs_outer = torch.mean(torch.abs(noise_outer), dim=(1,2,3), keepdim=True) + 1e-12
            noise_outer = noise_outer / mean_abs_outer
            
            # Outer Momentum
            momentum_outer = self.decay * momentum_outer + noise_outer
            
            x_adv = x_adv + self.alpha * momentum_outer.sign()
            x_adv = torch.clamp(x_adv, x - self.eps, x + self.eps)
            x_adv = torch.clamp(x_adv, 0, 1)
            
        return x_adv