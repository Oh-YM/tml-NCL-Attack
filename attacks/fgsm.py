import torch
from .base import BaseAttack

class FGSM(BaseAttack):
    def __init__(self, fusion, eps=8/255, **kwargs):
        # FGSM은 alpha = eps, steps = 1
        super().__init__(fusion, eps=eps, alpha=eps, steps=1, decay=0.0)

    def run(self, x, y):
        x_adv = x.clone().detach()
        # Fusion에게 Gradient 요청
        grad = self.fusion.get_aggregated_grad(x_adv, y, self)
        
        # Update (No Momentum, No Normalize usually, but keeping consistent sign)
        x_adv = x_adv + self.alpha * grad.sign()
        x_adv = torch.clamp(x_adv, x - self.eps, x + self.eps)
        x_adv = torch.clamp(x_adv, 0, 1)
        return x_adv