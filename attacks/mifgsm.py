import torch
from .base import BaseAttack

class MIFGSM(BaseAttack):
    def run(self, x, y):
        x_adv = x.clone().detach()
        momentum = torch.zeros_like(x)
        
        for _ in range(self.steps):
            grad = self.fusion.get_aggregated_grad(x_adv, y, self)
            
            # Normalize by L1 norm
            grad = grad / (grad.abs().mean(dim=(1,2,3), keepdim=True) + 1e-12)
            
            # Update Momentum
            momentum = self.decay * momentum + grad
            
            # Update Image
            x_adv = x_adv + self.alpha * momentum.sign()
            x_adv = torch.clamp(x_adv, x - self.eps, x + self.eps)
            x_adv = torch.clamp(x_adv, 0, 1)
            
        return x_adv