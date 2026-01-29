import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import FusionBase

class AdaEAFusion(FusionBase):
    def __init__(self, beta=10.0, threshold=0.0):
        super().__init__(models=None, device=None)
        self.ada_beta = beta
        self.ada_threshold = threshold
        self.loss_func = nn.CrossEntropyLoss()

    def _agm(self, models, x_adv, labels, grads, attack_instance):
        """Adaptive Gradient Modulation (Methodology Preserved)"""
        with torch.no_grad():
            w = torch.zeros(len(models), device=x_adv.device)
            alpha = attack_instance.alpha
            
            # AGM을 위한 Look-ahead (Gradient 기반)
            adv_exps = [x_adv + alpha * g.sign() for g in grads]
            
            loss_self = []
            for j, model in enumerate(models):
                x_in = attack_instance.apply_transforms(adv_exps[j]) if hasattr(attack_instance, 'apply_transforms') else adv_exps[j]
                loss_self.append(self.loss_func(model(x_in), labels))
            
            for j in range(len(models)):
                for k in range(len(models)):
                    if j == k: continue
                    x_in_cross = attack_instance.apply_transforms(adv_exps[j]) if hasattr(attack_instance, 'apply_transforms') else adv_exps[j]
                    loss_cross = self.loss_func(models[k](x_in_cross), labels)
                    
                    if loss_self[k] > 1e-6:
                        w[j] += (loss_cross / loss_self[k]) * self.ada_beta
                    else:
                        w[j] += loss_cross * self.ada_beta
            
            w = F.softmax(w, dim=0)
        return w

    def _drf(self, grads):
        """Diversity Regularization Factor (Methodology Preserved)"""
        num_models = len(grads)
        if num_models < 2: return torch.ones(grads[0].shape[0], 1, 1, 1, device=grads[0].device)
        
        sim_map_sum = torch.zeros(grads[0].size(0), 224, 224, device=grads[0].device)
        for i in range(num_models):
            for j in range(num_models):
                if i == j: continue
                sim = F.cosine_similarity(grads[i], grads[j], dim=1, eps=1e-8)
                sim_map_sum += sim
                
        final_map = sim_map_sum / (num_models * (num_models - 1))
        mask = torch.zeros_like(final_map)
        mask[final_map >= self.ada_threshold] = 1.0
        return mask.unsqueeze(1)

    def get_aggregated_grad(self, x, y, attack_instance):
        models = attack_instance.model 
        
        # Leaf Variable 에러 방지
        x_temp = x.detach().clone()
        x_temp.requires_grad = True
        
        # 1. 개별 Logit 및 Gradient 계산 (AGM, DRF용)
        # 원본 코드는 DRF와 AGM 계산을 위해 개별 Gradient가 필요하므로 미리 계산함
        outputs = []
        grads = []
        
        for model in models:
            x_in = attack_instance.apply_transforms(x_temp) if hasattr(attack_instance, 'apply_transforms') else x_temp
            logit = model(x_in)
            outputs.append(logit)
            
            loss = self.loss_func(logit, y)
            g = torch.autograd.grad(loss, x_temp, retain_graph=True)[0]
            grads.append(g)
            
        # 2. AGM 가중치 계산
        w = self._agm(models, x, y, grads, attack_instance)

        # 3. [수정됨] Logit Ensemble & Gradient Calculation
        # 원본: output = sum(w * outputs) -> loss -> grad
        weighted_logits = torch.zeros_like(outputs[0])
        for j in range(len(models)):
            weighted_logits += w[j] * outputs[j]
            
        # 합쳐진 Logit에 대해 Gradient 계산
        # (x_temp의 그래프가 살아있어야 함 -> retain_graph=True 사용했음)
        fused_loss = self.loss_func(weighted_logits, y)
        grad_fused = torch.autograd.grad(fused_loss, x_temp)[0]
            
        # 4. DRF 마스킹 적용
        mask = self._drf(grads)
        grad_fused = grad_fused * mask
        
        return grad_fused