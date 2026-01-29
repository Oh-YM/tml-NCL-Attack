import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import AttackBase

class MICWA(AttackBase):
    def __init__(self, model, eps=8/255, alpha=2/255, steps=10, decay=1.0, use_di=False, **kwargs):
        super().__init__(model, eps, alpha, steps, decay)
        self.models = self.model if isinstance(self.model, list) else [self.model]
        self.reverse_step_size = self.alpha / 3
        self.inner_step_size = self.alpha
        self.mu = decay # decay 파라미터를 momentum factor(mu)로 사용
        self.use_di = use_di

    def forward(self, x, y):
        x = x.clone().detach().to(self.device)
        y = y.clone().detach().to(self.device)
        x_orig = x.clone().detach()
        momentum_outer = torch.zeros_like(x)
        
        for _ in range(self.steps):
            # 1. Reverse Step
            x.requires_grad = True
            logits = torch.zeros(x.shape[0], 1000).to(self.device)
            for m in self.models:
                # [DI 적용]
                x_in = self.apply_transforms(x) if self.use_di else x
                logits += m(x_in)
            
            loss_reverse = F.cross_entropy(logits / len(self.models), y)
            grad_reverse = torch.autograd.grad(loss_reverse, x)[0].detach()
            x.requires_grad = False
            x = x - self.reverse_step_size * grad_reverse.sign()
            
            delta = torch.clamp(x - x_orig, -self.eps, self.eps)
            x = torch.clamp(x_orig + delta, 0, 1).detach()
            
            # 2. Inner Optimization
            inner_momentum = torch.zeros_like(x)
            for m in self.models:
                x.requires_grad = True
                x_in = self.apply_transforms(x) if self.use_di else x
                loss_inner = F.cross_entropy(m(x_in), y)
                grad_inner = torch.autograd.grad(loss_inner, x)[0].detach()
                x.requires_grad = False
                
                grad_l2_norm = torch.norm(grad_inner.view(x.shape[0], -1), p=2, dim=1).view(-1, 1, 1, 1) + 1e-12
                normalized_grad = grad_inner / grad_l2_norm
                
                # Momentum (mu = self.decay)
                inner_momentum = self.mu * inner_momentum + normalized_grad
                x = x + self.inner_step_size * inner_momentum
                
                delta = torch.clamp(x - x_orig, -self.eps, self.eps)
                x = torch.clamp(x_orig + delta, 0, 1).detach()

            # 3. Outer Update
            fake_grad = x - x_orig
            fake_grad_l1_norm = torch.norm(fake_grad.view(x.shape[0], -1), p=1, dim=1).view(-1, 1, 1, 1) + 1e-12
            normalized_fake_grad = fake_grad / fake_grad_l1_norm
            
            momentum_outer = self.mu * momentum_outer + normalized_fake_grad
            x = x_orig + self.alpha * momentum_outer.sign()
            
            delta = torch.clamp(x - x_orig, -self.eps, self.eps)
            x = torch.clamp(x_orig + delta, 0, 1).detach()
            
        return x