import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import AttackBase

class FGSM(AttackBase):
    def __init__(self, model, eps=8/255, **kwargs):
        # FGSM은 alpha, steps, decay가 필요 없지만 AttackBase 규격을 맞춤
        super().__init__(model, eps=eps, alpha=None, steps=1, decay=0.0, **kwargs)

    def forward(self, x, y):
        x = x.clone().detach().to(self.device)
        y = y.clone().detach().to(self.device)
        
        x.requires_grad = True
        
        # apply_transforms 호출
        x_in = self.apply_transforms(x)
        
        if self.fusion:
            grad = self.fusion.get_aggregated_grad(x, y, self)
        else:
            grad = torch.zeros_like(x)
            for m in self.model:
                # 단일 스텝 공격이므로 get_grad_from_model 바로 사용
                output = m(x_in)
                loss = F.cross_entropy(output, y)
                g = torch.autograd.grad(loss, x)[0]
                grad += g
            grad /= len(self.model)
            
        x_adv = x + self.eps * grad.sign()
        x_adv = torch.clamp(x_adv, 0, 1).detach()
        return x_adv