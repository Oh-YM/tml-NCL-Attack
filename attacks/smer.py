import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .base import BaseAttack

class WeightSelection(nn.Module):
    def __init__(self, num_models):
        super().__init__()
        # 학습 가능한 가중치 파라미터
        self.weight = nn.Parameter(torch.ones(num_models))

    def forward(self, x, index):
        return self.weight[index] * x

class SMER(BaseAttack):
    """
    SMER (Stochastic Momentum Ensemble Reweighting)
    """
    def __init__(self, fusion, eps=16/255, alpha=1.6/255, steps=10, decay=1.0, **kwargs):
        super().__init__(fusion, eps=eps, alpha=alpha, steps=steps, decay=decay)
        # SMER 특유의 하이퍼파라미터
        self.m = len(fusion.models)
        self.m_smer = self.m * 4  # Inner loop iter
        self.method = 'SMER'

    def run(self, x, y):
        x = x.clone().detach().to(self.device)
        y = y.clone().detach().to(self.device)
        
        # Initialize variables
        x_adv = x.clone().detach()
        momentum = torch.zeros_like(x)
        
        # Weight Selection Module & Optimizer
        weight_module = WeightSelection(self.m).to(self.device)
        optimizer = torch.optim.SGD(weight_module.parameters(), lr=2e-2, weight_decay=2e-3)

        for _ in range(self.steps):
            x_inner = x_adv.clone().detach()
            grad_inner = torch.zeros_like(x)
            noise_last = torch.zeros_like(x)
            
            # Model Shuffling Options
            options = []
            for _ in range(int(self.m_smer / self.m)):
                opts = list(range(self.m))
                np.random.shuffle(opts)
                options.extend(opts)
            
            # --- SMER Inner Loop ---
            for j in range(self.m_smer):
                model_idx = options[j]
                model = self.fusion.models[model_idx]
                
                # 1. Calculate Inner Gradient with Weights
                x_inner.requires_grad = True
                
                # Input Diversity 적용
                x_in = self.apply_transforms(x_inner)
                
                out_logits = model(x_in)
                out_weighted = weight_module(out_logits, model_idx)
                loss_inner = F.cross_entropy(out_weighted, y)
                
                noise_im_inner = torch.autograd.grad(loss_inner, x_inner)[0]
                x_inner.requires_grad = False

                # 2. Update Weights (Outer Loss -> Optimizer Step)
                # 전체 모델의 가중치 평균 로직에 대한 CrossEntropy 최소화
                group_logits = 0
                for m_idx, m_model in enumerate(self.fusion.models):
                    logits = m_model(x_inner) # Transform 없이 평가 (원본 코드 로직 참조)
                    weighted_logits = weight_module(logits, m_idx)
                    group_logits += weighted_logits / self.m
                
                # SMER 원본 로직: Minimize negative log loss (Maximize Entropy?) -> Update Weights
                # 원본 코드: outer_loss = -torch.log(loss) where loss is CE
                # 하지만 CE는 이미 log_softmax를 포함하므로, 여기서는 원본 의도대로 구현
                loss_group = F.cross_entropy(group_logits, y)
                outer_loss = -torch.log(loss_group + 1e-10) 
                
                optimizer.zero_grad()
                outer_loss.backward()
                optimizer.step()

                # 3. Update Inner Image
                # Normalize Gradient
                mean_abs = torch.mean(torch.abs(noise_im_inner), dim=(1,2,3), keepdim=True) + 1e-12
                noise_norm = noise_im_inner / mean_abs
                
                grad_inner = grad_inner + noise_norm
                
                # Update x_inner (using alpha/beta)
                x_inner = x_inner + self.alpha * grad_inner.sign()
                x_inner = torch.clamp(x_inner, x - self.eps, x + self.eps)
                x_inner = torch.clamp(x_inner, 0, 1)
                
                noise_last = grad_inner.clone()

            # --- Outer Update ---
            # Inner Loop의 마지막 누적 노이즈를 사용하여 Outer Update
            mean_abs_outer = torch.mean(torch.abs(noise_last), dim=(1,2,3), keepdim=True) + 1e-12
            final_grad = noise_last / mean_abs_outer
            
            momentum = self.decay * momentum + final_grad # 원본 코드는 grad = noise + momentum * grad 방식 (순서 주의)
            
            x_adv = x_adv + self.alpha * momentum.sign()
            x_adv = torch.clamp(x_adv, x - self.eps, x + self.eps)
            x_adv = torch.clamp(x_adv, 0, 1)

        return x_adv