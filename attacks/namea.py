import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from functools import partial
from .base import AttackBase
import sys
import os

# utils 경로 설정
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.split_attention import get_att_mask

class NAMEA(AttackBase):
    def __init__(self, model, eps=8/255, alpha=2/255, steps=10, decay=1.0, **kwargs):
        super().__init__(model, eps, alpha, steps, decay, **kwargs)
        self.models = self.model if isinstance(self.model, list) else [self.model]
        self.m = len(self.models)
        self.m_smer = self.m * 4 
        self.hook_handles = []
        
        # 모델별 Threshold
        self.threshold_list = [0.63] * 8 + [0.65] * 4 + [0.85] * 4
        if len(self.threshold_list) < self.m_smer:
            self.threshold_list += [0.65] * (self.m_smer - len(self.threshold_list))

    def _clip_by_tensor(self, t, t_min, t_max):
        result = (t >= t_min).float() * t + (t < t_min).float() * t_min
        result = (result <= t_max).float() * result + (result > t_max).float() * t_max
        return result

    # --- Hooks (동일함) ---
    def cnn_layerwise_gradient_scaling_hook(self, module, grad_in, grad_out, layer_index, total_layers, alpha=0.5, beta=2.5):
        scale_factor = alpha + beta * (total_layers / (layer_index + 1))
        return tuple(g * scale_factor if g is not None else None for g in grad_in)

    def attn_tgr(self, module, grad_in, grad_out, gamma):
        if grad_in[0] is None: return grad_in
        mask = torch.ones_like(grad_in[0]) * gamma
        out_grad = mask * grad_in[0][:]
        return (out_grad,)

    def v_tgr(self, module, grad_in, grad_out, name):
        if grad_in[0] is None: return grad_in
        grad = grad_in[0]
        
        if grad.dim() == 3:
            B, N, D = grad.shape
            grad_reshaped = grad
        elif grad.dim() == 2:
            grad_reshaped = grad
            return grad_in 
        else:
            return grad_in

        t_mus = torch.mean(torch.abs(grad_reshaped), dim=1) 
        mu = torch.mean(t_mus)
        std = torch.std(t_mus)
        threshold = mu - 0.5 * std
        
        t_factor_bool = t_mus < threshold
        t_temp = torch.tanh(torch.abs((t_mus - mu) / (std + 1e-6)))
        t_factor = torch.where(t_factor_bool, torch.tensor(1.0).to(grad.device), t_temp)
        
        if grad.dim() == 3:
            grad_scaled = grad * t_factor.unsqueeze(1)
        else:
            grad_scaled = grad
        return (grad_scaled,)

    def mlp_tgr(self, module, grad_in, grad_out, gamma):
        if grad_in[0] is None: return grad_in
        mask = torch.ones_like(grad_in[0]) * gamma
        out_grad = mask * grad_in[0][:]
        return tuple(out_grad if i==0 else g for i, g in enumerate(grad_in))

    def register_hooks(self, model_wrapper, model_idx):
        real_model = model_wrapper.module if hasattr(model_wrapper, 'module') else model_wrapper
        if hasattr(real_model, 'model'): real_model = real_model.model # NormalizationWrapper 벗기기

        model_name = real_model.__class__.__name__.lower()
        
        if 'resnet' in model_name or 'inception' in model_name:
            layers = list(real_model.children())
            total_layers = len(layers)
            start_idx = total_layers // 3
            for i, layer in enumerate(layers[start_idx:], start=start_idx):
                if isinstance(layer, (nn.Conv2d, nn.Linear)):
                    h = layer.register_full_backward_hook(
                        lambda mod, gin, gout: self.cnn_layerwise_gradient_scaling_hook(mod, gin, gout, i, total_layers)
                    )
                    self.hook_handles.append(h)
        elif 'vit' in model_name or 'deit' in model_name:
            if hasattr(real_model, 'blocks'):
                blocks = real_model.blocks
                for i, block in enumerate(blocks):
                    self.hook_handles.append(block.attn.attn_drop.register_full_backward_hook(
                        partial(self.attn_tgr, gamma=0.5)))
                    self.hook_handles.append(block.attn.qkv.register_full_backward_hook(
                        partial(self.v_tgr, name=f"blocks[{i}].attn.qkv")))
                    self.hook_handles.append(block.mlp.register_full_backward_hook(
                        partial(self.mlp_tgr, gamma=1.0)))

    def remove_hooks(self):
        for h in self.hook_handles:
            h.remove()
        self.hook_handles = []

    def forward(self, x, y):
        x = x.clone().detach().to(self.device)
        y = y.clone().detach().to(self.device)
        
        image_min = self._clip_by_tensor(x - self.eps, 0.0, 1.0)
        image_max = self._clip_by_tensor(x + self.eps, 0.0, 1.0)
        
        x_adv = x.clone().detach()
        x_local = x.clone().detach() 
        
        noise_inner_global = [torch.zeros_like(x) for _ in range(self.m_smer)]
        
        for step in range(self.steps):
            options = []
            for _ in range(int(np.ceil(self.m_smer / self.m))):
                opts = list(range(self.m))
                np.random.shuffle(opts)
                options.extend(opts)
            
            grad_list_pre = [] 
            
            # 1. Meta-Train Phase
            # [FIX] detach() 호출로 Leaf Variable로 초기화
            x_inner = x_adv.detach()
            x_inner.requires_grad = True
            grad_inner1 = torch.zeros_like(x)
            
            for j in range(self.m_smer):
                model_idx = options[j]
                model = self.models[model_idx]
                
                out = model(self.apply_transforms(x_inner))
                loss = F.cross_entropy(out, y)
                g = torch.autograd.grad(loss, x_inner, retain_graph=True)[0]
                
                g_norm = g / (torch.mean(torch.abs(g), dim=(1,2,3), keepdim=True) + 1e-12)
                grad_inner1 = self.decay * grad_inner1 + g_norm
                
                # Update x_inner
                # [중요] 연산 결과인 x_inner는 더 이상 Leaf가 아님. 다음 루프나 사용처에서 주의 필요
                x_inner = x_inner + self.alpha * grad_inner1.sign()
                x_inner = self._clip_by_tensor(x_inner, image_min, image_max)
                
                grad_list_pre.append(grad_inner1.clone())

            # 2. Meta-Test Phase
            x_inner_noatt = x_local.detach() # 초기화 시 detach
            grad_inner2 = torch.zeros_like(x)
            grad_inner_before = torch.zeros_like(x)
            
            for k in range(self.m_smer):
                self.remove_hooks()
                model_idx = options[k]
                model = self.models[model_idx]
                real_model = model.module if hasattr(model, 'module') else model
                if hasattr(real_model, 'model'): real_model = real_model.model

                real_model_name = real_model.__class__.__name__.lower()
                if 'resnet' in real_model_name: target_name = 'res18'
                elif 'inception' in real_model_name: target_name = 'incv3'
                elif 'vit' in real_model_name: target_name = 'vit'
                else: target_name = 'deit'
                
                try:
                    # x_inner는 위 루프의 결과물이므로 grad 추적 중일 수 있음 -> detach해서 마스크 계산
                    no_att1 = get_att_mask(x_inner.detach(), y, model=[model], 
                                          threshold=self.threshold_list[k], model_name=target_name)
                except Exception as e:
                    no_att1 = torch.ones_like(x_inner)
                
                no_att_raw = no_att1
                no_att1 = 1 - no_att1 
                
                self.register_hooks(model, model_idx)
                
                noise_padding = torch.randn_like(x_inner_noatt)
                
                # [FIX] x_perturbed 생성 시 detach() 필수
                # x_inner_noatt가 루프를 돌며 업데이트되므로 그래프가 깊어짐. 여기서 끊어줌.
                x_perturbed = x_inner_noatt * no_att1 + \
                              torch.clamp(noise_padding * no_att_raw, 0, 1)
                x_perturbed = torch.clamp(x_perturbed, 0, 1).detach() # 핵심 수정
                x_perturbed.requires_grad = True
                
                out_noatt = model(self.apply_transforms(x_perturbed))
                loss2 = F.cross_entropy(out_noatt, y)
                g2 = torch.autograd.grad(loss2, x_perturbed)[0]
                
                g2_norm = g2 / (torch.mean(torch.abs(g2), dim=(1,2,3), keepdim=True) + 1e-12)
                grad_inner2 = 1.0 * grad_inner2 + g2_norm 
                
                grad_combined = 1.0 * grad_list_pre[k] * no_att_raw + 1.0 * grad_inner2 * no_att1
                grad_combined = grad_combined / (torch.mean(torch.abs(grad_combined), dim=(1,2,3), keepdim=True) + 1e-12)
                grad_inner_before = grad_inner_before + grad_combined
                
                x_inner_noatt = x_inner_noatt + self.alpha * grad_inner2.sign()
                x_inner_noatt = self._clip_by_tensor(x_inner_noatt, image_min, image_max)
                
                noise_inner_global[k] = grad_inner_before.clone()
            
            grad_final = noise_inner_global[-1]
            
            x_adv = x_adv + self.alpha * grad_final.sign()
            x_local = x_local + self.alpha * grad_final.sign()
            
            x_adv = self._clip_by_tensor(x_adv, image_min, image_max)
            x_local = self._clip_by_tensor(x_local, image_min, image_max)
            
            self.remove_hooks() 

        return x_adv