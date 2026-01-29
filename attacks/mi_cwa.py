import torch
import torch.nn.functional as F
from .base import AttackBase

class MICWA(AttackBase):
    def __init__(self, model, eps=8/255, alpha=2/255, steps=10, decay=1.0, **kwargs):
        # [중요] **kwargs 전달
        super().__init__(model, eps, alpha, steps, decay, **kwargs)
        self.models = self.model if isinstance(self.model, list) else [self.model]
        self.reverse_step_size = self.alpha / 3
        self.inner_step_size = self.alpha
        self.mu = decay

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
                # [자동 DI]
                logits += m(self.apply_transforms(x))
            
            loss_reverse = F.cross_entropy(logits / len(self.models), y)
            grad_reverse = torch.autograd.grad(loss_reverse, x)[0].detach()
            x.requires_grad = False
            x = x - self.reverse_step_size * grad_reverse.sign()
            x = torch.clamp(x_orig + torch.clamp(x - x_orig, -self.eps, self.eps), 0, 1).detach()
            
            # 2. Inner Optimization
            inner_momentum = torch.zeros_like(x)
            for m in self.models:
                x.requires_grad = True
                loss_inner = F.cross_entropy(m(self.apply_transforms(x)), y)
                grad_inner = torch.autograd.grad(loss_inner, x)[0].detach()
                x.requires_grad = False
                
                norm = torch.norm(grad_inner.view(x.shape[0], -1), p=2, dim=1).view(-1, 1, 1, 1) + 1e-12
                inner_momentum = self.mu * inner_momentum + (grad_inner / norm)
                x = x + self.inner_step_size * inner_momentum
                x = torch.clamp(x_orig + torch.clamp(x - x_orig, -self.eps, self.eps), 0, 1).detach()

            # 3. Outer Update
            fake_grad = x - x_orig
            norm = torch.norm(fake_grad.view(x.shape[0], -1), p=1, dim=1).view(-1, 1, 1, 1) + 1e-12
            momentum_outer = self.mu * momentum_outer + (fake_grad / norm)
            x = x_orig + self.alpha * momentum_outer.sign()
            x = torch.clamp(x_orig + torch.clamp(x - x_orig, -self.eps, self.eps), 0, 1).detach()
            
        return x