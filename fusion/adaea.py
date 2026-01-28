import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import FusionBase

class AdaEAFusion(FusionBase):
    def __init__(self, beta=10.0, threshold=0.0): # threshold 기본값 수정 (-0.3 -> 0.0 등 튜닝 필요할수도)
        super().__init__()
        self.ada_beta = beta
        self.ada_threshold = threshold
        self.loss_func = nn.CrossEntropyLoss()

    def _agm(self, models, x_adv, labels, grads, attack_instance):
        # AGM 로직 이식
        with torch.no_grad():
            w = torch.zeros(len(models), device=x_adv.device)
            
            # 1. 각 모델의 Gradient 방향으로 한 스텝 더 가본 임시 공격 예제 생성
            # (공격 인스턴스의 alpha 값을 가져와야 함)
            alpha = attack_instance.alpha
            adv_exps = [x_adv + alpha * g.sign() for g in grads]
            
            # 2. Self Loss 계산
            loss_self = []
            for j, model in enumerate(models):
                # Input Diversity 적용 필요 (attack_instance의 메서드 활용)
                # 하지만 Fusion 단계에서는 보통 이미 변환된 이미지가 들어오거나, 
                # 여기서 다시 변환을 걸어야 함. 원본 코드는 여기서 다시검.
                x_in = attack_instance.input_diversity(adv_exps[j]) if hasattr(attack_instance, 'input_diversity') else adv_exps[j]
                loss_self.append(self.loss_func(model(x_in), labels))
            
            # 3. Cross Loss 계산 및 가중치 누적
            for j in range(len(models)):
                for k in range(len(models)):
                    if j == k: continue
                    x_in_cross = attack_instance.input_diversity(adv_exps[j]) if hasattr(attack_instance, 'input_diversity') else adv_exps[j]
                    loss_cross = self.loss_func(models[k](x_in_cross), labels)
                    
                    if loss_self[k] > 1e-6:
                        w[j] += (loss_cross / loss_self[k]) * self.ada_beta
                    else:
                        w[j] += loss_cross * self.ada_beta
            
            w = F.softmax(w, dim=0)
        return w

    def _drf(self, grads):
        # DRF 로직 이식
        num_models = len(grads)
        # 메모리 효율을 위해 루프 최적화 가능하지만 원본 로직 유지
        # grads[0] shape: [B, C, H, W]
        # map shape: [B, 1, H, W] 가정 (채널 차원 평균내서 사용하는지 확인 필요, 보통 픽셀단위)
        # 원본 코드는 [Batch, 1, 224, 224]로 마스크 생성
        
        sim_map_sum = torch.zeros(grads[0].size(0), 224, 224, device=grads[0].device)
        
        for i in range(num_models):
            for j in range(num_models):
                if i == j: continue
                # Cosine Similarity (Dim=1 is Channel)
                # [B, C, H, W] -> [B, H, W]
                sim = F.cosine_similarity(grads[i], grads[j], dim=1, eps=1e-8)
                sim_map_sum += sim
                
        final_map = sim_map_sum / (num_models * (num_models - 1))
        
        mask = torch.zeros_like(final_map)
        mask[final_map >= self.ada_threshold] = 1.0
        # mask[final_map < self.ada_threshold] = 0.0 (이미 0)
        
        return mask.unsqueeze(1) # [B, 1, H, W]

    def __call__(self, models, x_adv, labels, attack_instance=None):
        # 1. 각 모델 Gradient 계산
        grads = []
        x_temp = x_adv.detach().clone()
        x_temp.requires_grad = True
        
        # 여기서 Input Diversity를 적용한 x_temp를 쓸지 여부는 attack_instance에 따름
        # 보통 Fusion 내부에서 각 모델별로 그래디언트를 뽑음
        for model in models:
            # DI 적용
            x_in = attack_instance.input_diversity(x_temp) if hasattr(attack_instance, 'input_diversity') else x_temp
            loss = self.loss_func(model(x_in), labels)
            g = torch.autograd.grad(loss, x_temp, retain_graph=True)[0] # retain_graph for safety
            grads.append(g)
            
        # 2. AGM Weights
        if attack_instance:
            w = self._agm(models, x_adv, labels, grads, attack_instance)
        else:
            w = torch.ones(len(models), device=x_adv.device) / len(models) # Fallback

        # 3. Weighted Sum
        grad_fused = torch.zeros_like(grads[0])
        for j in range(len(models)):
            grad_fused += w[j] * grads[j]
            
        # 4. DRF Masking
        mask = self._drf(grads)
        # mask shape: [B, 1, H, W], grad shape: [B, C, H, W] -> Broadcasting
        grad_fused = grad_fused * mask
        
        return grad_fused