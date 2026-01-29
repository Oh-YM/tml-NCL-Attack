import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
from .base import FusionBase

class GCRA(FusionBase):
    """
    G-CRA (Global-Consensus Rectified Attack)
    - Methodology Preserved
    - Fixed compatibility issues with AttackBase
    """
    def __init__(self, models, device, num_rectify=16, decay=1.0, is_simple=False):
        super().__init__(models, device)
        self.num_rectify = num_rectify
        self.decay = decay
        self.ada_beta = 10.0
        self.is_simple = is_simple

    def _compute_global_anchor(self, x_base, y, attack_instance):
        # 1. Local Snapshots
        local_snapshots = [attack_instance.get_grad_from_model(m, x_base, y) for m in self.models]
        
        if self.is_simple: 
            anchor = torch.mean(torch.stack(local_snapshots), dim=0)
            return anchor, local_snapshots

        # 2. Consensus Weighting
        with torch.no_grad():
            w = torch.zeros(len(self.models), device=self.device)
            loss_func = nn.CrossEntropyLoss()
            
            adv_candidates = [x_base + attack_instance.alpha * g.sign() for g in local_snapshots]
            loss_self = []
            
            for j, model in enumerate(self.models):
                x_in = attack_instance.apply_transforms(adv_candidates[j])
                loss_self.append(loss_func(model(x_in), y))

            for j in range(len(self.models)):
                for k in range(len(self.models)):
                    if j == k: continue
                    x_in_cross = attack_instance.apply_transforms(adv_candidates[j])
                    loss_cross = loss_func(self.models[k](x_in_cross), y)
                    
                    if loss_self[k] > 1e-6: 
                        w[j] += (loss_cross / loss_self[k]) * self.ada_beta
                    else: 
                        w[j] += loss_cross * self.ada_beta
            
            weights = F.softmax(w, dim=0)

        global_anchor = torch.zeros_like(x_base)
        for k in range(len(self.models)):
            global_anchor += weights[k] * local_snapshots[k]
            
        return global_anchor, local_snapshots

    def get_aggregated_grad(self, x, y, attack_instance):
        # [수정] Leaf Variable 안전 장치
        x = x.detach() 

        # Phase 1: Global Consensus
        global_anchor, local_snapshots = self._compute_global_anchor(x, y, attack_instance)
        
        # Phase 2: Variance-Reduced Rectification Loop
        x_inner = x.clone().detach() # Detach to start new graph
        grad_rectified = torch.zeros_like(x)
        last_update_direction = torch.zeros_like(x)
        
        # [수정] method 이름 안전하게 가져오기 (없으면 'Unknown')
        method_name = getattr(attack_instance, 'method', 'Unknown')
        
        model_indices = []
        for j in range(self.num_rectify):
            if not self.is_simple:
                if not model_indices:
                    model_indices = list(range(len(self.models)))
                    random.shuffle(model_indices)
                idx = model_indices.pop()
            else:
                idx = np.random.randint(len(self.models))
            
            selected_model = self.models[idx]
            snapshot_k = local_snapshots[idx]
            
            # Gradient at current inner point
            grad_current = attack_instance.get_grad_from_model(selected_model, x_inner, y)
            
            # Rectification
            grad_direction = grad_current - (snapshot_k - global_anchor)
            
            # [수정] method_name 변수 사용 (기존 코드 버그 수정)
            if method_name != 'FGSM':
                mean_abs = torch.mean(torch.abs(grad_direction), dim=(1,2,3), keepdim=True) + 1e-12
                grad_direction = grad_direction / mean_abs
            
            grad_rectified = self.decay * grad_rectified + grad_direction
            
            # Update Inner X
            step = attack_instance.alpha * grad_rectified.sign()
            x_inner = x_inner + step
            x_inner = torch.clamp(x + torch.clamp(x_inner - x, -attack_instance.eps, attack_instance.eps), 0, 1).detach()
            
            last_update_direction = grad_rectified.clone()
        
        # Final Direction
        if method_name != 'FGSM':
            mean_abs_outer = torch.mean(torch.abs(last_update_direction), dim=(1,2,3), keepdim=True) + 1e-12
            final_grad = last_update_direction / mean_abs_outer
        else:
            final_grad = last_update_direction
            
        return final_grad