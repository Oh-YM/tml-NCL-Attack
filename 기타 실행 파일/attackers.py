import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import copy

class DI_Transform(nn.Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p
    def forward(self, x):
        if torch.rand(1).item() > self.p: return x
        h, w = x.shape[-2], x.shape[-1]
        scale = torch.empty(1).uniform_(0.7, 1.0).item()
        new_h, new_w = int(h * scale), int(w * scale)
        resized_x = F.interpolate(x, size=(new_h, new_w), mode='bilinear', align_corners=False)
        pad_h, pad_w = h - new_h, w - new_w
        pad_left = pad_w // 2; pad_right = pad_w - pad_left
        pad_top = pad_h // 2; pad_bottom = pad_h - pad_top
        return F.pad(resized_x, (pad_left, pad_right, pad_top, pad_bottom))

class BaseAttacker:
    def __init__(self, models, method='MI-FGSM', eps=8/255, alpha=2/255, steps=10, decay=1.0):
        self.models = models
        self.method = method
        self.eps = eps
        self.device = next(models[0].parameters()).device
        
        # Method Settings
        self.use_di = (method in ['DI-FGSM', 'DMI-FGSM'])
        self.use_vmi = (method == 'VMI-FGSM')
        self.decay = 0.0 if method in ['FGSM', 'I-FGSM', 'DI-FGSM', 'PGD'] else decay
        self.steps = 1 if method == 'FGSM' else steps
        self.alpha = eps if method == 'FGSM' else alpha
        
        self.di = DI_Transform(p=0.5) if self.use_di else None
        self.vmi_samples = 5
        self.vmi_beta = 1.5
        
        # DPA (Diverse Parameter Augmentation) 설정
        # 여기서는 기본적으로 False로 두고, 필요시 켤 수 있게 설계
        self.use_dpa = False 
        self.dpa_std = 0.001 # 파라미터 흔드는 강도

    def _augment_parameters(self, model):
        """모델 파라미터에 노이즈 추가 (DPA)"""
        backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                backup[name] = param.data.clone()
                # 가중치에 정규분포 노이즈 추가
                noise = torch.randn_like(param.data) * self.dpa_std
                param.data.add_(noise)
        return backup

    def _restore_parameters(self, model, backup):
        """모델 파라미터 복구"""
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.data = backup[name]

    def get_grad(self, model, x, y):
        # 1. DPA 적용 (파라미터 흔들기)
        backup = None
        if self.use_dpa:
            backup = self._augment_parameters(model)

        # 2. Gradient 계산 (기존 로직)
        if self.use_vmi:
            grad_acc = torch.zeros_like(x)
            for _ in range(self.vmi_samples):
                noise = torch.randn_like(x) * (self.eps * self.vmi_beta)
                x_neighbor = (x + noise).detach()
                x_neighbor.requires_grad = True
                output = model(x_neighbor)
                loss = F.cross_entropy(output, y)
                grad_acc += torch.autograd.grad(loss, x_neighbor)[0]
            grad = grad_acc / self.vmi_samples
        else:
            x_curr = x.detach().clone(); x_curr.requires_grad = True
            x_in = self.di(x_curr) if self.use_di else x_curr
            output = model(x_in)
            loss = F.cross_entropy(output, y)
            grad = torch.autograd.grad(loss, x_curr)[0]

        # 3. DPA 복구 (파라미터 원상복귀)
        if self.use_dpa:
            self._restore_parameters(model, backup)
            
        return grad

# [SimpleAvg, AdaEA]
class SingleLoopAttacker(BaseAttacker):
    def __init__(self, models, fusion_mode='SimpleAvg', use_drf=False, **kwargs):
        super().__init__(models, **kwargs)
        self.fusion_mode = fusion_mode
        self.use_drf = use_drf
        self.ada_beta = 10.0
        self.ada_threshold = -0.3

    def _agm(self, x_base, grads, y):
        with torch.no_grad():
            w = torch.zeros(len(self.models), device=self.device)
            loss_func = nn.CrossEntropyLoss()
            adv_exps = [x_base + self.alpha * g.sign() for g in grads]
            loss_self = [loss_func(model(adv_exps[j] if not self.use_di else self.di(adv_exps[j])), y) for j, model in enumerate(self.models)]
            for j in range(len(self.models)):
                for k in range(len(self.models)):
                    if j == k: continue
                    inp_cross = adv_exps[j] if not self.use_di else self.di(adv_exps[j])
                    loss_cross = loss_func(self.models[k](inp_cross), y)
                    if loss_self[k] > 1e-6: w[j] += (loss_cross / loss_self[k]) * self.ada_beta
                    else: w[j] += loss_cross * self.ada_beta
            w = F.softmax(w, dim=0)
        return w

    def _drf(self, grads):
        num_models = len(grads)
        sim_map_sum = torch.zeros(grads[0].shape[0], 1, 224, 224, device=self.device)
        for i in range(num_models):
            row_sum = torch.zeros(grads[0].shape[0], 224, 224, device=self.device)
            for j in range(num_models):
                if i == j: continue
                sim = F.cosine_similarity(grads[i], grads[j], dim=1, eps=1e-8)
                row_sum += sim
            sim_map_sum += row_sum.unsqueeze(1)
        final_map = sim_map_sum / (num_models * (num_models - 1))
        mask = torch.zeros_like(final_map)
        mask[final_map >= self.ada_threshold] = 1.0
        mask[final_map < self.ada_threshold] = 0.0
        return mask

    def attack(self, x, y):
        x, y = x.to(self.device), y.to(self.device)
        
        if self.method == 'PGD':
            # Epsilon 범위 내에서 무작위 노이즈 추가 후 시작
            x_adv = x + torch.empty_like(x).uniform_(-self.eps, self.eps)
            x_adv = torch.clamp(x_adv, 0, 1) # 이미지 범위(0~1) 클리핑
        else:
            x_adv = x.clone().detach() # 기존 로직
            
        if self.method != 'PGD':
            x_adv = x_adv + 0.001 * torch.randn_like(x)
            x_adv = torch.clamp(x_adv, 0, 1)
            
        momentum = torch.zeros_like(x)
        
        for _ in range(self.steps):
            x_adv = x_adv.detach(); x_adv.requires_grad = True
            grads = [self.get_grad(m, x_adv, y) for m in self.models]
            
            if self.fusion_mode == 'SimpleAvg':
                grad = torch.mean(torch.stack(grads), dim=0)
            elif self.fusion_mode == 'AdaEA':
                w = self._agm(x_adv, grads, y)
                grad = torch.zeros_like(grads[0])
                for j in range(len(self.models)):
                    grad += w[j] * grads[j]
                if self.use_drf: grad = grad * self._drf(grads)
            
            if self.method != 'FGSM':
                grad = grad / (grad.abs().mean(dim=(1,2,3), keepdim=True) + 1e-12)
            
            momentum = self.decay * momentum + grad
            x_adv = x_adv + self.alpha * momentum.sign()
            
            # Projection (Eps Ball)
            x_adv = torch.clamp(x + torch.clamp(x_adv - x, -self.eps, self.eps), 0, 1)
            
        return x_adv

# [SVRE, WA-S-SVRE]
class DoubleLoopAttacker(BaseAttacker):
    def __init__(self, models, fusion_mode='WA-S-SVRE', m_svrg=16, **kwargs):
        super().__init__(models, **kwargs)
        self.fusion_mode = fusion_mode
        self.m_svrg = m_svrg
        self.ada_beta = 10.0

    def _get_agm_weights(self, x_base, y):
        grads = [self.get_grad(m, x_base, y) for m in self.models]
        if self.fusion_mode == 'SVRE': 
            return torch.ones(len(self.models), device=self.device)/len(self.models), grads

        with torch.no_grad():
            w = torch.zeros(len(self.models), device=self.device)
            loss_func = nn.CrossEntropyLoss()
            adv_exps = [x_base + self.alpha * g.sign() for g in grads]
            loss_self = [loss_func(model(adv_exps[j] if not self.use_di else self.di(adv_exps[j])), y) for j, model in enumerate(self.models)]
            for j in range(len(self.models)):
                for k in range(len(self.models)):
                    if j == k: continue
                    inp_cross = adv_exps[j] if not self.use_di else self.di(adv_exps[j])
                    loss_cross = loss_func(self.models[k](inp_cross), y)
                    if loss_self[k] > 1e-6: w[j] += (loss_cross / loss_self[k]) * self.ada_beta
                    else: w[j] += loss_cross * self.ada_beta
            w = F.softmax(w, dim=0)
        return w, grads

    def attack(self, x, y):
        x, y = x.to(self.device), y.to(self.device)

        if self.method == 'PGD':
            x_adv = x + torch.empty_like(x).uniform_(-self.eps, self.eps)
            x_adv = torch.clamp(x_adv, 0, 1)
        else:
            x_adv = x.clone().detach() + 0.001 * torch.randn_like(x)
            x_adv = torch.clamp(x_adv, 0, 1)
            
        grad_global = torch.zeros_like(x)

        for t in range(self.steps):
            weights, snapshot_grads = self._get_agm_weights(x_adv, y)
            grad_ensemble = torch.zeros_like(x)
            for k in range(len(self.models)):
                grad_ensemble += weights[k] * snapshot_grads[k]
            
            x_inner = x_adv.clone().detach(); grad_inner = torch.zeros_like(x); last_noise = torch.zeros_like(x)
            model_indices = []
            
            for j in range(self.m_svrg):
                if self.fusion_mode == 'WA-S-SVRE':
                    if not model_indices:
                        model_indices = list(range(len(self.models)))
                        random.shuffle(model_indices)
                    idx = model_indices.pop()
                else: idx = np.random.randint(len(self.models))
                
                model = self.models[idx]
                noise_x = self.get_grad(model, x_adv, y)         
                noise_x_inner = self.get_grad(model, x_inner, y) 
                
                noise_inner = noise_x_inner - (noise_x - grad_ensemble)
                if self.method != 'FGSM':
                    mean_abs = torch.mean(torch.abs(noise_inner), dim=(1,2,3), keepdim=True) + 1e-12
                    noise_inner = noise_inner / mean_abs
                grad_inner = self.decay * grad_inner + noise_inner
                x_inner = x_inner + self.alpha * grad_inner.sign()
                x_inner = torch.clamp(x + torch.clamp(x_inner - x, -self.eps, self.eps), 0, 1)
                last_noise = grad_inner.clone()
            
            if self.method != 'FGSM':
                mean_abs_outer = torch.mean(torch.abs(last_noise), dim=(1,2,3), keepdim=True) + 1e-12
                noise_outer = last_noise / mean_abs_outer
            else: noise_outer = last_noise

            grad_global = self.decay * grad_global + noise_outer
            x_adv = x_adv + self.alpha * grad_global.sign()
            x_adv = torch.clamp(x + torch.clamp(x_adv - x, -self.eps, self.eps), 0, 1)
        return x_adv