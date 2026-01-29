import torch
import torch.nn as nn
from .base import AttackBase

class MIFGSM(AttackBase):
    """
    MI-FGSM: Momentum Iterative FGSM
    """
    def __init__(self, model, eps=8/255, alpha=2/255, steps=10, decay=1.0, **kwargs):
        # **kwargs를 통해 prob 등을 받아서 부모에게 전달
        super().__init__(model, eps, alpha, steps, decay, **kwargs)

    def forward(self, x, y):
        x = x.clone().detach().to(self.device)
        y = y.clone().detach().to(self.device)
        
        momentum = torch.zeros_like(x)
        x_adv = x.clone().detach()

        for _ in range(self.steps):
            x_adv.requires_grad = True
            
            # AttackBase의 apply_transforms 사용 (DI 자동 적용)
            x_in = self.apply_transforms(x_adv)
            
            # Fusion 모델이든 단일 모델이든 self.model은 리스트임
            # FusionBase가 없으면 직접 평균, 있으면 Fusion 로직 사용
            if self.fusion:
                # Fusion 객체를 사용하는 경우 (AdaEA, G-CRA 등)
                grad = self.fusion.get_aggregated_grad(x_adv, y, self)
            else:
                # SimpleAvg (Fusion 없이 직접 평균)
                grad = torch.zeros_like(x)
                for m in self.model:
                    g = self.get_grad_from_model(m, x_adv, y)
                    grad += g
                grad /= len(self.model)

            # Update Momentum
            grad = grad / (torch.mean(torch.abs(grad), dim=(1,2,3), keepdim=True) + 1e-12)
            momentum = self.decay * momentum + grad

            # Update Image
            x_adv = x_adv.detach() + self.alpha * momentum.sign()
            delta = torch.clamp(x_adv - x, -self.eps, self.eps)
            x_adv = torch.clamp(x + delta, 0, 1).detach()
            
        return x_adv