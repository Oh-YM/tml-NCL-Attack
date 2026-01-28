import torch
import torch.nn.functional as F
from .base import BaseAttack

class CWA(BaseAttack):
    """
    CWA (Cosine Similarity Weighted Averaging) - arXiv 2023
    'Rethinking Model Ensemble in Transfer-based Adversarial Attacks'
    """
    def __init__(self, fusion, eps=16/255, alpha=3.2/255, steps=10, decay=1.0, 
                 beta=50, r_size=16/255/15, inner_step_size=250, **kwargs):
        super().__init__(fusion, eps=eps, alpha=alpha, steps=steps, decay=decay)
        self.beta = beta
        self.r_size = r_size
        self.inner_step_size = inner_step_size
        self.K = len(fusion.models) # 앙상블 모델 개수
        self.method = 'CWA'

    def update_delta(self, delta, data, grad, step_size):
        # CWA 전용 Delta 업데이트 로직
        delta = delta + step_size * grad
        delta = torch.clamp(delta, -self.eps, self.eps)
        delta = torch.clamp(data + delta, 0, 1) - data
        return delta

    def run(self, x, y):
        x = x.clone().detach().to(self.device)
        y = y.clone().detach().to(self.device)

        # Random Start (CWA는 보통 사용)
        delta = torch.zeros_like(x).uniform_(-self.eps, self.eps).to(self.device)
        delta = torch.clamp(x + delta, 0, 1) - x
        
        inner_momentum = torch.zeros_like(x)
        outer_momentum = torch.zeros_like(x)

        # CWA Optimization Loop
        for _ in range(self.steps):
            original_delta = delta.clone().detach()
            
            # 1. Ensemble Gradient Calculation
            # Fusion 모듈에 위임하지 않고 직접 순회 (CWA 특유의 로직 때문)
            x_adv = x + delta
            
            # Global Loss & Gradient
            total_loss = 0
            for model in self.fusion.models:
                # Input Diversity 적용
                x_in = self.apply_transforms(x_adv)
                output = model(x_in)
                total_loss += F.cross_entropy(output, y)
            
            avg_loss = total_loss / self.K
            grad = torch.autograd.grad(avg_loss, delta)[0]

            # 2. Update Inner Delta (Look-ahead)
            inner_delta = delta.clone().detach()
            inner_delta = self.update_delta(inner_delta, x, grad, -self.r_size)

            # 3. Model-wise Inner Loop
            for k in range(self.K):
                model = self.fusion.models[k]
                inner_delta.requires_grad = True
                
                # Input Diversity
                x_in_k = self.apply_transforms(x + inner_delta)
                output_k = model(x_in_k)
                loss_k = F.cross_entropy(output_k, y)
                
                inner_k_grad = torch.autograd.grad(loss_k, inner_delta)[0]
                inner_delta.requires_grad = False
                
                # Update Inner Momentum (Normalized L2)
                grad_norm = torch.norm(inner_k_grad.reshape(x.shape[0], -1), p=2, dim=1).view(x.shape[0], 1, 1, 1)
                inner_momentum = self.decay * inner_momentum + inner_k_grad / (grad_norm + 1e-12)

                # Update Inner Delta
                inner_delta = inner_delta + self.inner_step_size * inner_momentum
                inner_delta = torch.clamp(inner_delta, -self.eps, self.eps)
                inner_delta = torch.clamp(x + inner_delta, 0, 1) - x

            # 4. Update Outer Momentum & Delta
            fake_grad = inner_delta - original_delta
            fake_grad_norm = torch.norm(fake_grad.reshape(x.shape[0], -1), p=1, dim=1).view(x.shape[0], 1, 1, 1)
            
            outer_momentum = outer_momentum * self.decay + fake_grad / (fake_grad_norm + 1e-12)
            
            delta = self.update_delta(delta, x, outer_momentum, self.alpha)

        return x + delta