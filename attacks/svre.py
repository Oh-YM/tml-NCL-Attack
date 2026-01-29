import torch
import torch.nn.functional as F
import numpy as np
from .base import AttackBase

class SVRE(AttackBase):
    def __init__(self, model, eps=8/255, alpha=2/255, steps=10, decay=1.0, m_svrg=16, **kwargs):
        # [중요] **kwargs 전달
        super().__init__(model, eps, alpha, steps, decay, **kwargs)
        self.m_svrg = m_svrg
        self.models = self.model if isinstance(self.model, list) else [self.model]

    def forward(self, x, y):
        x = x.clone().detach().to(self.device)
        y = y.clone().detach().to(self.device)
        momentum_outer = torch.zeros_like(x)
        x_adv = x.clone().detach()

        for t in range(self.steps):
            x_adv.requires_grad = True
            # [자동 DI]
            logits_list = [m(self.apply_transforms(x_adv)) for m in self.models]
            loss_full = F.cross_entropy(torch.mean(torch.stack(logits_list), dim=0), y)
            grad_full = torch.autograd.grad(loss_full, x_adv)[0].detach()
            x_adv.requires_grad = False
            
            x_inner = x_adv.clone().detach()
            momentum_inner = torch.zeros_like(x)
            final_inner_grad = torch.zeros_like(x)

            for j in range(self.m_svrg):
                idx = np.random.randint(len(self.models))
                model_curr = self.models[idx]
                
                # a) Current Gradient
                x_inner.requires_grad = True
                out_inner = model_curr(self.apply_transforms(x_inner))
                g_inner = torch.autograd.grad(F.cross_entropy(out_inner, y), x_inner)[0].detach()
                x_inner.requires_grad = False
                
                # b) Snapshot Gradient
                with torch.enable_grad():
                    temp_x = x_adv.detach().clone(); temp_x.requires_grad = True
                    out_snap = model_curr(self.apply_transforms(temp_x))
                    g_snap = torch.autograd.grad(F.cross_entropy(out_snap, y), temp_x)[0].detach()
                
                noise = (g_inner - g_snap + grad_full)
                noise = noise / (torch.mean(torch.abs(noise), dim=(1,2,3), keepdim=True) + 1e-12)
                momentum_inner = self.decay * momentum_inner + noise
                
                x_inner = torch.clamp(x_inner + self.alpha * momentum_inner.sign(), 0, 1)
                x_inner = torch.clamp(x + torch.clamp(x_inner - x, -self.eps, self.eps), 0, 1)
                final_inner_grad = momentum_inner.clone()

            noise_outer = final_inner_grad / (torch.mean(torch.abs(final_inner_grad), dim=(1,2,3), keepdim=True) + 1e-12)
            momentum_outer = self.decay * momentum_outer + noise_outer
            x_adv = x_adv + self.alpha * momentum_outer.sign()
            x_adv = torch.clamp(x + torch.clamp(x_adv - x, -self.eps, self.eps), 0, 1)
            
        return x_adv