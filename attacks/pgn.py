import torch
import torch.nn.functional as F
from .base import BaseAttack

class PGN(BaseAttack):
    """
    PGN (Penalizing Gradient Norm) - NeurIPS 2023
    Boosting Adversarial Transferability by Achieving Flat Local Maxima
    """
    def __init__(self, fusion, eps=16/255, alpha=1.6/255, beta=3.0, gamma=0.5, 
                 num_neighbor=20, steps=10, decay=1.0, **kwargs):
        super().__init__(fusion, eps=eps, alpha=alpha, steps=steps, decay=decay)
        
        # PGN 전용 하이퍼파라미터
        self.zeta = beta * eps      # 이웃 샘플링 범위 (Neighborhood Radius)
        self.gamma = gamma          # g1과 g2 섞는 비율
        self.num_neighbor = num_neighbor # 샘플링 횟수
        self.method = 'PGN'

    def get_averaged_gradient(self, x, y):
        """PGN 핵심 로직: 이웃 샘플링 + Look-ahead Gradient"""
        grad_accum = 0
        
        # Ensemble(Fusion) 모듈을 사용하므로, 
        # NCL 모델들의 '평균적인' Gradient 흐름을 따라가게 됩니다.
        
        for _ in range(self.num_neighbor):
            # 1. Random Neighbor Sampling (x_near)
            # x 주변에 무작위 노이즈를 더해 이웃 생성
            noise = torch.zeros_like(x).uniform_(-self.zeta, self.zeta).to(self.device)
            x_near = x + noise
            x_near = torch.clamp(x_near, 0, 1)

            # 2. First Gradient (g_1) at x_near
            # Fusion 모듈을 통해 모든 소스 모델의 Gradient를 합쳐서 가져옴
            g_1 = self.fusion.get_aggregated_grad(x_near, y, self)

            # 3. Compute Look-ahead Point (x_next)
            # g_1 방향(혹은 반대)으로 살짝 이동해봄
            # 논문 구현체에 따라 g_1을 L1 Normalize하여 step size 적용
            g_1_norm = g_1 / (g_1.abs().mean(dim=(1,2,3), keepdim=True) + 1e-12)
            
            # 원본 코드 로직: x_next = x_near - alpha * g_1
            # (Gradient Norm을 줄이는 방향 탐색을 위해 반대로 이동하는 것으로 추정)
            x_next = x_near - self.alpha * g_1_norm
            x_next = torch.clamp(x_next, 0, 1)

            # 4. Second Gradient (g_2) at x_next
            g_2 = self.fusion.get_aggregated_grad(x_next, y, self)

            # 5. Combine Gradients
            # (1-gamma)*g_1 + gamma*g_2
            grad_accum += (1 - self.gamma) * g_1 + self.gamma * g_2

        return grad_accum / self.num_neighbor

    def run(self, x, y):
        x_adv = x.clone().detach()
        momentum = torch.zeros_like(x)

        # PGN Loop
        for _ in range(self.steps):
            # 1. PGN 방식의 Averaged Gradient 계산
            # (get_aggregated_grad 대신 자체 구현한 get_averaged_gradient 사용)
            grad = self.get_averaged_gradient(x_adv, y)
            
            # 2. Normalize (L1 Norm)
            grad = grad / (grad.abs().mean(dim=(1,2,3), keepdim=True) + 1e-12)
            
            # 3. Momentum Update
            momentum = self.decay * momentum + grad
            
            # 4. Image Update
            x_adv = x_adv + self.alpha * momentum.sign()
            x_adv = torch.clamp(x_adv, x - self.eps, x + self.eps)
            x_adv = torch.clamp(x_adv, 0, 1)

        return x_adv