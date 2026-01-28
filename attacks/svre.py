import torch
import torch.nn.functional as F
import numpy as np
from .base import AttackBase # 가정한 Base Class

class SVRE(AttackBase):
    """
    SVRE: Stochastic Variance Reduced Ensemble Attack
    특징: 이중 루프를 사용하여 Gradient 분산을 줄임
    """
    def __init__(self, model, eps=16/255, alpha=1.6/255, steps=10, decay=1.0, m_svrg=3):
        super().__init__(model, eps, alpha, steps, decay)
        self.m_svrg = m_svrg  # Inner loop iterations

    def forward(self, images, labels):
        images = images.clone().detach().to(self.device)
        labels = labels.clone().detach().to(self.device)
        
        x = images.clone().detach()
        x.requires_grad = True
        
        momentum = torch.zeros_like(x)
        
        for t in range(self.steps):
            # 1. Snapshot Gradient (전체 앙상블)
            # Fusion 없이 단순 평균 Logit 사용 (Baseline)
            logits_list = [m(x) for m in self.model]
            ensemble_logits = torch.mean(torch.stack(logits_list), dim=0)
            loss_full = F.cross_entropy(ensemble_logits, labels)
            grad_full = torch.autograd.grad(loss_full, x)[0].detach()
            
            x_inner = x.clone()
            
            # 2. Inner Loop
            for j in range(self.m_svrg):
                # 랜덤 모델 선택
                idx = np.random.randint(len(self.model))
                model_curr = self.model[idx]
                
                # a) 현재 위치(x_inner)에서의 Gradient
                x_inner.requires_grad = True
                out_inner = model_curr(x_inner)
                loss_inner = F.cross_entropy(out_inner, labels)
                g_inner = torch.autograd.grad(loss_inner, x_inner)[0].detach()
                x_inner.requires_grad = False
                
                # b) 스냅샷 위치(x)에서의 Gradient
                # (메모리 절약을 위해 x에서 다시 계산)
                with torch.enable_grad():
                    temp_x = x.detach().clone(); temp_x.requires_grad = True
                    out_snap = model_curr(temp_x)
                    g_snap = torch.autograd.grad(F.cross_entropy(out_snap, labels), temp_x)[0].detach()
                
                # c) Variance Reduction Update
                # v_k = g_inner - g_snap + g_full
                noise = g_inner - g_snap + grad_full
                
                # Normalize
                noise = noise / (torch.mean(torch.abs(noise), dim=(1,2,3), keepdim=True) + 1e-12)
                
                # Momentum Update
                momentum = self.decay * momentum + noise
                
                # Update Image
                x_inner = x_inner + self.alpha * momentum.sign()
                x_inner = torch.clamp(x_inner, 0, 1) # 기본 클리핑
                
                # Budget 클리핑은 Outer Loop 기준으로 하는게 일반적이나 SVRE는 내부에서도 함
                delta = torch.clamp(x_inner - images, -self.eps, self.eps)
                x_inner = torch.clamp(images + delta, 0, 1).detach()
            
            x = x_inner # Outer Loop 갱신
            
        return x