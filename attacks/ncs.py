import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import BaseAttack

class NCS(BaseAttack):
    """
    NCS (Neighborhood Conditional Sampling) - arXiv 2405.16181
    Enhancing Adversarial Transferability Through Neighborhood Conditional Sampling
    """
    def __init__(self, fusion, eps=16/255, alpha=1.6/255, num_neighbor=20, 
                 kesai=2.0, gamma=0.15, lamada=0.16/255, steps=10, decay=1.0, **kwargs):
        super().__init__(fusion, eps=eps, alpha=alpha, steps=steps, decay=decay)
        
        # NCS 하이퍼파라미터
        self.num_neighbor = num_neighbor
        self.kesai = kesai * eps    # Uniform Noise Bound
        self.gamma = gamma * eps    # PGIA(방향성) 가중치
        self.lamada = lamada        # Loss 분산 페널티 계수
        self.method = 'NCS'

    def get_loss_and_grad(self, x, y):
        """
        특정 입력 x에 대해 앙상블 모델들의 '평균 Loss'와 'Aggregated Gradient'를 반환
        """
        # 1. Gradient는 Fusion 모듈이 계산
        grad = self.fusion.get_aggregated_grad(x, y, self)
        
        # 2. Loss는 여기서 직접 계산 (Ensemble Average Loss)
        # NCS는 Variance 계산을 위해 Loss 값이 필요함
        total_loss = 0
        criterion = nn.CrossEntropyLoss(reduction='none') # 배치별 Loss 유지
        
        for model in self.fusion.models:
            output = model(self.apply_transforms(x))
            total_loss += criterion(output, y)
        
        avg_loss = total_loss / len(self.fusion.models)
        return avg_loss, grad

    def get_points_gradient(self, x, delta, label, grad_pgia):
        """NCS 핵심: 샘플링된 포인트들의 Gradient와 Loss Variance를 결합"""
        b = x.shape[0]
        
        loss_list = []
        grad_list = []
        
        # Neighbor Sampling Loop
        for i in range(self.num_neighbor):
            # 1. Conditional Sampling
            # 무작위 노이즈 + 이전 스텝의 방향성(grad_pgia) 반영
            noise = torch.zeros_like(x).uniform_(-self.kesai, self.kesai).to(self.device)
            # grad_pgia가 [num_neighbor, b, c, h, w] 형태가 아니라, 방향성 벡터임
            # 원본 코드는 delta[i]를 쓰지만, 여기선 x_adv 기준으로 샘플링
            
            # grad_pgia는 (b, c, h, w) 형태여야 함.
            sample_delta = noise + self.gamma * grad_pgia
            x_sample = x + sample_delta
            x_sample = torch.clamp(x_sample, 0, 1)

            # 2. Get Loss & Gradient
            loss, grad = self.get_loss_and_grad(x_sample, label)
            
            loss_list.append(loss)
            grad_list.append(grad)

        # Stack Results
        # loss_stack: [num_neighbor, b]
        loss_stack = torch.stack(loss_list) 
        # grad_stack: [num_neighbor, b, c, h, w]
        grad_stack = torch.stack(grad_list)

        # 3. Calculate NCS Gradient (Expected Gradient - lambda * Variance Term)
        # Mean Gradient
        grad_mean = torch.mean(grad_stack, dim=0)
        
        # Variance Term Calculation
        # 식: (L_i - L_avg) * g_i
        loss_mean = torch.mean(loss_stack, dim=0, keepdim=True) # [1, b]
        diff = loss_stack - loss_mean # [N, b]
        
        # Broadcasting을 위해 차원 확장: [N, b, 1, 1, 1]
        diff = diff.view(self.num_neighbor, b, 1, 1, 1)
        
        # Variance Direction
        # Coefficient: 2 * (N-1) / N^2 (논문/코드 기준)
        coeff = 2 * (self.num_neighbor - 1) / (self.num_neighbor ** 2)
        variance_term = torch.sum(diff * grad_stack, dim=0) * coeff
        
        # Final Gradient
        final_grad = grad_mean - self.lamada * variance_term
        
        return final_grad

    def run(self, x, y):
        x_adv = x.clone().detach()
        momentum = torch.zeros_like(x)
        delta = torch.zeros_like(x) # Perturbation 누적값
        
        # PGIA (Previous Gradient Inversion Approximation) 초기화
        grad_pgia = torch.zeros_like(x)

        for _ in range(self.steps):
            # 1. Calculate NCS Gradient
            # x_adv 대신 x + delta 구조를 쓰거나 x_adv를 직접 씀. 
            # NCS는 delta 기반 샘플링을 하므로 x_adv 기준 샘플링으로 구현
            gradient = self.get_points_gradient(x_adv, delta, y, grad_pgia)

            # 2. Update PGIA (방향성 업데이트)
            # 현재 Gradient의 L1 정규화 값으로 업데이트
            grad_norm = gradient / (torch.mean(torch.abs(gradient), dim=(1,2,3), keepdim=True) + 1e-12)
            grad_pgia = grad_norm.detach() # 다음 스텝의 샘플링 가이드로 사용

            # 3. Update Momentum
            # gradient sum이 아니라 mean을 이미 구했으므로 그대로 사용
            momentum = self.decay * momentum + gradient

            # 4. Update Image
            # Momentum Sign
            x_adv = x_adv + self.alpha * momentum.sign()
            
            # Projection
            x_adv = torch.clamp(x_adv, x - self.eps, x + self.eps)
            x_adv = torch.clamp(x_adv, 0, 1)
            
            # Delta 업데이트 (다음 스텝 샘플링 범위 계산용)
            delta = x_adv - x

        return x_adv