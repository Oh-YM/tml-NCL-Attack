import torch
import torch.nn.functional as F
from .base import BaseAttack

class GRA(BaseAttack):
    """
    Gradient Relevance Attack (ICCV 2023)
    Boosting Adversarial Transferability via Gradient Relevance Attack
    """
    def __init__(self, fusion, eps=8/255, alpha=1.6/255, beta=3.5, 
                 num_neighbor=20, steps=10, decay=1.0, **kwargs):
        super().__init__(fusion, eps=eps, alpha=alpha, steps=steps, decay=decay)
        
        # GRA 전용 하이퍼파라미터
        self.num_neighbor = num_neighbor
        self.radius = beta * eps
        self.eta = 0.94 # Decay Indicator 감쇠 계수
        self.method = 'GRA'

    def get_average_gradient(self, x, y):
        """이웃 샘플들의 평균 Gradient 계산 (Fusion 모듈 사용)"""
        grad_sum = torch.zeros_like(x)
        
        for _ in range(self.num_neighbor):
            # 1. 이웃 샘플링 (랜덤 노이즈 추가)
            noise = torch.zeros_like(x).uniform_(-self.radius, self.radius).to(self.device)
            x_neighbor = x + noise
            
            # 2. Fusion 모듈을 통해 Gradient 계산
            # (Neighbor에 대해서도 앙상블/Fusion 적용)
            g = self.fusion.get_aggregated_grad(x_neighbor, y, self)
            grad_sum += g

        return grad_sum / self.num_neighbor

    def get_cosine_similarity(self, grad_curr, grad_avg):
        """현재 Gradient와 평균 Gradient 간의 코사인 유사도 계산"""
        flat_curr = grad_curr.view(grad_curr.size(0), -1)
        flat_avg = grad_avg.view(grad_avg.size(0), -1)

        cos_sim = F.cosine_similarity(flat_curr, flat_avg, dim=1)
        # 차원 맞추기 (N, 1, 1, 1)
        return cos_sim.view(-1, 1, 1, 1)

    def get_decay_indicator(self, M, momentum_curr, momentum_last):
        """Decay Indicator 업데이트 (진동 감지 시 Step Size 조절)"""
        # 부호가 같으면(방향 유지) 1, 다르면(진동) 0
        eq_m = (momentum_last.sign() == momentum_curr.sign()).float()
        di_m = 1.0 - eq_m
        
        # 진동하면 eta만큼 줄이고, 아니면 유지
        # 논문 수식: M_{t+1} = M_t * (1[sign equal] + eta * 1[sign diff])
        M_new = M * (eq_m + di_m * self.eta)
        return M_new

    def run(self, x, y):
        x_adv = x.clone().detach()
        
        # PGD/MI-FGSM과 달리 Random Start는 보통 안 씀 (논문 세팅)
        # 필요하면 추가 가능: if self.random_start: ...

        momentum = torch.zeros_like(x)
        last_momentum = torch.zeros_like(x)
        
        # Decay Indicator 초기화
        M = torch.full_like(x, 1 / self.eta)

        for _ in range(self.steps):
            # 1. 현재 위치의 Gradient (g_t)
            grad_curr = self.fusion.get_aggregated_grad(x_adv, y, self)
            
            # 2. 이웃들의 평균 Gradient (g_avg)
            # 주의: 계산 비용이 높음 (num_neighbor 만큼 추가 연산)
            grad_avg = self.get_average_gradient(x_adv, y)
            
            # 3. 코사인 유사도 (s)
            s = self.get_cosine_similarity(grad_curr, grad_avg)
            
            # 4. 가중치 적용 Gradient (g_new)
            # 유사도가 높으면 현재 Gradient 신뢰, 낮으면 평균 Gradient 신뢰
            weighted_grad = s * grad_curr + (1 - s) * grad_avg
            
            # 5. Momentum 업데이트
            # GRA에서는 Normalize를 보통 안하고 바로 Momentum에 넣거나, 
            # 논문 구현체에 따라 L1 Normalize를 하기도 함. 
            # 여기서는 BaseAttack과의 통일성을 위해 L1 Normalize 적용
            weighted_grad = weighted_grad / (weighted_grad.abs().mean(dim=(1,2,3), keepdim=True) + 1e-12)
            
            last_momentum = momentum.clone()
            momentum = self.decay * momentum + weighted_grad
            
            # 6. Decay Indicator (M) 업데이트
            if _ > 0: # 첫 스텝은 last_momentum이 0이므로 패스하거나 그대로
                M = self.get_decay_indicator(M, momentum, last_momentum)
            
            # 7. 이미지 업데이트 (Step Size에 M 적용)
            # alpha * M * sign(momentum)
            x_adv = x_adv + self.alpha * M * momentum.sign()
            x_adv = torch.clamp(x_adv, x - self.eps, x + self.eps)
            x_adv = torch.clamp(x_adv, 0, 1)

        return x_adv