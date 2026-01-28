import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
from .base import BaseFusion

class GCRA(BaseFusion):
    """
    G-CRA (Global-Consensus Rectified Attack)
    A novel variance-reduced optimization framework for adversarial transferability.
    
    Mechanisms:
    1. Global Anchor Construction: Computes a reliability-weighted global direction.
    2. Variance-Reduced Rectification: Corrects local model gradients towards the global anchor.
    """
    def __init__(self, models, device, num_rectify=16, decay=1.0, is_simple=False):
        super().__init__(models, device)
        self.num_rectify = num_rectify  # Rectification steps (m in SVRG)
        self.decay = decay              # Momentum decay for inner loop
        self.ada_beta = 10.0            # Temperature for consensus weights
        self.is_simple = is_simple      # True: Uniform weights (Vanilla SVRE style)

    def _compute_global_anchor(self, x_base, y, attack_instance):
        """
        Step 1: Construct Global Anchor (전역 기준점 생성)
        - 각 모델의 Gradient(Local Snapshots)를 계산하고,
        - 상호 기여도(Contribution)를 평가하여 가중치를 부여,
        - 최종적인 'Global Anchor' 방향을 도출함.
        """
        # 1. Local Snapshots (각 모델의 현재 제안 방향)
        local_snapshots = [attack_instance.get_grad_from_model(m, x_base, y) for m in self.models]
        
        # 단순 버전 (Uniform Weight)
        if self.is_simple: 
            anchor = torch.mean(torch.stack(local_snapshots), dim=0)
            return anchor, local_snapshots

        # 2. Consensus Weighting (합의 가중치 계산 - AdaEA 로직 재해석)
        with torch.no_grad():
            w = torch.zeros(len(self.models), device=self.device)
            loss_func = nn.CrossEntropyLoss()
            
            # 가상 공격(Look-ahead)을 통해 신뢰도 평가
            adv_candidates = [x_base + attack_instance.alpha * g.sign() for g in local_snapshots]
            
            # Self-Loss (자신이 만든 예제에 대한 Loss)
            loss_self = []
            for j, model in enumerate(self.models):
                x_in = attack_instance.apply_transforms(adv_candidates[j])
                loss_self.append(loss_func(model(x_in), y))

            # Cross-Loss (다른 모델이 만든 예제에 대한 Loss)
            for j in range(len(self.models)): # j번째 모델이 만든 예제를
                for k in range(len(self.models)): # k번째 모델이 평가
                    if j == k: continue
                    x_in_cross = attack_instance.apply_transforms(adv_candidates[j])
                    loss_cross = loss_func(self.models[k](x_in_cross), y)
                    
                    # 기여도 누적 (Self Loss 대비 Cross Loss 비율)
                    if loss_self[k] > 1e-6: 
                        w[j] += (loss_cross / loss_self[k]) * self.ada_beta
                    else: 
                        w[j] += loss_cross * self.ada_beta
            
            # Normalize Weights
            weights = F.softmax(w, dim=0)

        # 3. Aggregate to Global Anchor
        global_anchor = torch.zeros_like(x_base)
        for k in range(len(self.models)):
            global_anchor += weights[k] * local_snapshots[k]
            
        return global_anchor, local_snapshots

    def get_aggregated_grad(self, x, y, attack_instance):
        """
        Main Optimization Step
        """
        # --- Phase 1: Global Consensus ---
        # 전역 기준점(Anchor)과 각 모델의 스냅샷 확보
        global_anchor, local_snapshots = self._compute_global_anchor(x, y, attack_instance)
        
        # --- Phase 2: Variance-Reduced Rectification Loop ---
        # 내부 루프를 돌며 미세 조정 (Rectification)
        x_inner = x.clone().detach()
        grad_rectified = torch.zeros_like(x)
        last_update_direction = torch.zeros_like(x)
        
        # 모델 인덱스 셔플링 (Stochasticity)
        model_indices = []
        
        for j in range(self.num_rectify):
            # Stochastic Model Selection
            if not self.is_simple:
                if not model_indices:
                    model_indices = list(range(len(self.models)))
                    random.shuffle(model_indices)
                idx = model_indices.pop()
            else:
                idx = np.random.randint(len(self.models))
            
            selected_model = self.models[idx]
            snapshot_k = local_snapshots[idx] # g_snapshot
            
            # Gradient at current inner point
            grad_current = attack_instance.get_grad_from_model(selected_model, x_inner, y)
            
            # ★ Core of G-CRA: Rectification Equation ★
            # "현재 모델의 방향(grad_current)을 믿되, 
            # 그 모델이 Anchor에서 벗어난 정도(snapshot - anchor)만큼을 보정해준다."
            # g_new = g_current - (g_snapshot - g_anchor)
            grad_direction = grad_current - (snapshot_k - global_anchor)
            
            # Normalize (Non-FGSM methods typically use normalized gradients)
            method_name = getattr(attack_instance, 'method', 'Unknown')
            if method_name != 'FGSM':
                mean_abs = torch.mean(torch.abs(grad_direction), dim=(1,2,3), keepdim=True) + 1e-12
                grad_direction = grad_direction / mean_abs
            
            # Accumulate Rectified Gradient (Inner Momentum)
            grad_rectified = self.decay * grad_rectified + grad_direction
            
            # Update Inner X (Trajectory Search)
            x_inner = x_inner + attack_instance.alpha * grad_rectified.sign()
            x_inner = torch.clamp(x + torch.clamp(x_inner - x, -attack_instance.eps, attack_instance.eps), 0, 1)
            
            last_update_direction = grad_rectified.clone()
        
        # --- Final Direction ---
        # 보정된 최종 방향 반환
        if attack_instance.method != 'FGSM':
            mean_abs_outer = torch.mean(torch.abs(last_update_direction), dim=(1,2,3), keepdim=True) + 1e-12
            final_grad = last_update_direction / mean_abs_outer
        else:
            final_grad = last_update_direction
            
        return final_grad