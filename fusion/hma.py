# DPA 논문 방법론의 일부분.

import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import BaseFusion

class HMA(BaseFusion):
    """
    HMA (Hard Model Annealing) - CVPR 2025
    Part of 'Discrete Prototype Attack' logic.
    Dynamically assigns higher weights to models with higher loss (Hard Models).
    """
    def __init__(self, models, device, T=3.0):
        super().__init__(models, device)
        self.T = T  # Annealing Temperature

    def get_aggregated_grad(self, x, y, attack_instance):
        grads = []
        losses = []
        # reduction='none'을 써야 개별 샘플의 loss를 볼 수 있으나, 
        # 여기서는 모델별 평균 Loss를 기준으로 가중치를 둡니다.
        loss_func = nn.CrossEntropyLoss()

        # 1. 각 모델별 Loss와 Gradient 계산
        for model in self.models:
            x_curr = x.detach().clone(); x_curr.requires_grad = True
            
            # Input Diversity 적용 (Attack Instance의 transform 활용)
            x_in = attack_instance.apply_transforms(x_curr)
            
            output = model(x_in)
            loss = loss_func(output, y)
            losses.append(loss.item())
            
            # Create graph=False to save memory
            g = torch.autograd.grad(loss, x_curr, retain_graph=False)[0]
            grads.append(g)

        # 2. Hard Model Weighting (Softmax with Temperature)
        # Loss가 높을수록(어려운 모델일수록) 가중치를 높게 줌
        losses_tensor = torch.tensor(losses, device=self.device)
        weights = F.softmax(losses_tensor / self.T, dim=0)

        # 3. Aggregation
        final_grad = torch.zeros_like(grads[0])
        for k in range(len(self.models)):
            final_grad += weights[k] * grads[k]
            
        return final_grad