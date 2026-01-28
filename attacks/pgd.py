import torch
from .ifgsm import IFGSM

class PGD(IFGSM):
    def run(self, x, y):
        x_adv = x.clone().detach()
        
        # Random Start (핵심)
        x_adv = x_adv + torch.empty_like(x).uniform_(-self.eps, self.eps)
        x_adv = torch.clamp(x_adv, 0, 1)
        
        # 이후 로직은 IFGSM(MIFGSM)과 동일 (run 메서드 상속받지 않고 재정의하거나, 부모 호출)
        # 여기서는 변수 초기화 후 루프를 직접 돕니다.
        momentum = torch.zeros_like(x) # decay=0이라 영향 없음

        for _ in range(self.steps):
            grad = self.fusion.get_aggregated_grad(x_adv, y, self)
            # PGD는 보통 grad normalize를 안 하기도 하지만, TransferAttack 설정 따름
            grad = grad / (grad.abs().mean(dim=(1,2,3), keepdim=True) + 1e-12)
            
            x_adv = x_adv + self.alpha * grad.sign()
            x_adv = torch.clamp(x_adv, x - self.eps, x + self.eps)
            x_adv = torch.clamp(x_adv, 0, 1)
            
        return x_adv