import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from functools import partial
from .base import AttackBase
import sys
import os

# split_attention.py를 import 하기 위해 경로 설정
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.split_attention import get_att_mask

class NAMEA(AttackBase):
    """
    NAMEA: Noise-Augmented Meta-Learning Ensemble Attack
    - Attention 기반 Gradient Scaling Hook 사용
    - Meta-Learning 방식의 Ensemble 최적화
    - Core Logic: Meta-Train(Basic Grad) -> Meta-Test(Hooked Grad + Noise on Non-Attn)
    """
    def __init__(self, model, eps=8/255, alpha=2/255, steps=10, decay=1.0, **kwargs):
        super().__init__(model, eps, alpha, steps, decay, **kwargs)
        # 단일 모델이든 리스트든 리스트로 관리
        self.models = self.model if isinstance(self.model, list) else [self.model]
        self.m = len(self.models)
        self.m_smer = self.m * 4  # NAMEA는 모델 수의 4배만큼 Meta Step 수행
        self.hook_handles = []
        
        # 모델별 Threshold (CNN용, 원본 코드 값 유지 + 확장)
        self.threshold_list = [0.63] * 8 + [0.65] * 4 + [0.85] * 4
        if len(self.threshold_list) < self.m_smer:
            self.threshold_list += [0.65] * (self.m_smer - len(self.threshold_list))

    def _clip_by_tensor(self, t, t_min, t_max):
        result = (t >= t_min).float() * t + (t < t_min).float() * t_min
        result = (result <= t_max).float() * result + (result > t_max).float() * t_max
        return result

    # --- Hooks Definition (모델 내부 Gradient 조작) ---
    def cnn_layerwise_gradient_scaling_hook(self, module, grad_in, grad_out, layer_index, total_layers, alpha=0.5, beta=2.5):
        scale_factor = alpha + beta * (total_layers / (layer_index + 1))
        return tuple(g * scale_factor if g is not None else None for g in grad_in)

    def attn_tgr(self, module, grad_in, grad_out, gamma):
        if grad_in[0] is None: return grad_in
        mask = torch.ones_like(grad_in[0]) * gamma
        out_grad = mask * grad_in[0][:]
        return (out_grad,)

    def v_tgr(self, module, grad_in, grad_out, name):
        """ViT/DeiT Token-wise Gradient Scaling"""
        if grad_in[0] is None: return grad_in
        grad = grad_in[0]
        
        # Shape Handling
        if grad.dim() == 3:
            B, N, D = grad.shape
            grad_reshaped = grad
        elif grad.dim() == 2:
            # (B*N, D) -> (B, N, D) 복원은 배치 사이즈 정보가 필요하므로 
            # 여기선 간단히 원본 유지 (안정성 우선)
            grad_reshaped = grad
            # 복잡한 로직 대신 Skip (안전장치)
            return grad_in 
        else:
            return grad_in

        # Token-wise Statistics
        # [B, N, D] -> [B, D] (Mean over Tokens)
        t_mus = torch.mean(torch.abs(grad_reshaped), dim=1) 
        mu = torch.mean(t_mus)
        std = torch.std(t_mus)
        threshold = mu - 0.5 * std
        
        # Scaling Logic
        t_factor_bool = t_mus < threshold
        t_temp = torch.tanh(torch.abs((t_mus - mu) / (std + 1e-6)))
        
        # t_factor 구성
        t_factor = torch.where(t_factor_bool, torch.tensor(1.0).to(grad.device), t_temp)
        
        # Apply Scaling [B, N, D] * [B, 1, D] (Broadcast)
        if grad.dim() == 3:
            grad_scaled = grad * t_factor.unsqueeze(1)
        else:
            grad_scaled = grad # Fallback
            
        return (grad_scaled,)

    def mlp_tgr(self, module, grad_in, grad_out, gamma):
        if grad_in[0] is None: return grad_in
        mask = torch.ones_like(grad_in[0]) * gamma
        out_grad = mask * grad_in[0][:]
        # 첫 번째 요소만 수정하고 나머지는 그대로 반환
        return tuple(out_grad if i==0 else g for i, g in enumerate(grad_in))

    # --- Hook Registration ---
    def register_hooks(self, model_wrapper, model_idx):
        # DataParallel이나 Wrapper가 있을 경우 내부 모델 추출
        real_model = model_wrapper.module if hasattr(model_wrapper, 'module') else model_wrapper
        model_name = real_model.__class__.__name__.lower()
        
        # CNN (ResNet, Inception)
        if 'resnet' in model_name or 'inception' in model_name:
            # timm 모델 등에서는 children() 순회로 레이어 접근
            layers = list(real_model.children())
            total_layers = len(layers)
            start_idx = total_layers // 3
            
            for i, layer in enumerate(layers[start_idx:], start=start_idx):
                if isinstance(layer, (nn.Conv2d, nn.Linear)):
                    h = layer.register_full_backward_hook(
                        lambda mod, gin, gout: self.cnn_layerwise_gradient_scaling_hook(mod, gin, gout, i, total_layers)
                    )
                    self.hook_handles.append(h)
                    
        # ViT / DeiT
        elif 'vit' in model_name or 'deit' in model_name:
            if hasattr(real_model, 'blocks'):
                blocks = real_model.blocks
                for i, block in enumerate(blocks):
                    # 1. Attention Drop Hook
                    self.hook_handles.append(block.attn.attn_drop.register_full_backward_hook(
                        partial(self.attn_tgr, gamma=0.5)))
                    # 2. QKV Hook
                    self.hook_handles.append(block.attn.qkv.register_full_backward_hook(
                        partial(self.v_tgr, name=f"blocks[{i}].attn.qkv")))
                    # 3. MLP Hook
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
        x_local = x.clone().detach() # No-Attention perturbation용 보조 변수
        
        # Accumulators
        noise_inner_global = [torch.zeros_like(x) for _ in range(self.m_smer)]
        
        # Main Attack Loop
        for step in range(self.steps):
            
            # --- Shuffle Models Strategy ---
            options = []
            for _ in range(int(np.ceil(self.m_smer / self.m))):
                opts = list(range(self.m))
                np.random.shuffle(opts)
                options.extend(opts)
            
            grad_list_pre = [] # Meta-Train Gradient 저장용
            
            # ==========================
            # 1. Meta-Train Phase (Basic Gradient)
            # ==========================
            x_inner = x_adv.detach()
            x_inner.requires_grad = True
            grad_inner1 = torch.zeros_like(x)
            
            for j in range(self.m_smer):
                model_idx = options[j]
                model = self.models[model_idx]
                
                # Apply DI if needed (AttackBase's method)
                out = model(self.apply_transforms(x_inner))
                loss = F.cross_entropy(out, y)
                g = torch.autograd.grad(loss, x_inner, retain_graph=True)[0]
                
                # Normalize
                g_norm = g / (torch.mean(torch.abs(g), dim=(1,2,3), keepdim=True) + 1e-12)
                grad_inner1 = self.decay * grad_inner1 + g_norm
                
                # Update Inner Image
                x_inner = x_inner + self.alpha * grad_inner1.sign()
                x_inner = self._clip_by_tensor(x_inner, image_min, image_max)
                
                grad_list_pre.append(grad_inner1.clone())

            # ==========================
            # 2. Meta-Test Phase (Hooks + Noise)
            # ==========================
            x_inner_noatt = x_local.detach()
            x_inner_noatt.requires_grad = True
            grad_inner2 = torch.zeros_like(x)
            grad_inner_before = torch.zeros_like(x)
            
            for k in range(self.m_smer):
                self.remove_hooks() # 이전 훅 제거
                model_idx = options[k]
                model = self.models[model_idx]
                
                # A) Get Attention Mask
                # split_attention.py의 get_att_mask 사용
                # get_att_mask는 [B, 3, H, W] 마스크를 반환 (0: Low Attn, 1: High Attn)
                # 모델 이름 매핑 (split_attention.py가 인식하는 이름으로)
                real_model_name = model.__class__.__name__.lower()
                if 'resnet' in real_model_name: target_name = 'res18'
                elif 'inception' in real_model_name: target_name = 'incv3'
                elif 'vit' in real_model_name: target_name = 'vit'
                else: target_name = 'deit' # DeiT or others
                
                # Attention Map 추출 (GradCAM 등 사용)
                # 모델을 리스트 형태로 넘겨야 split_attention 내부 로직(model[-1])과 호환될 수 있음
                # 하지만 여기선 단일 모델 인스턴스이므로, 리스트로 감싸서 전달
                try:
                    # x_inner(Meta-Train된 이미지)를 기준으로 마스크 생성
                    no_att1 = get_att_mask(x_inner, y, model=[model], 
                                          threshold=self.threshold_list[k], model_name=target_name)
                except Exception as e:
                    # 실패 시 마스크 없이 진행 (Fallback)
                    # print(f"Warning: Mask gen failed ({e}), using ones.")
                    no_att1 = torch.ones_like(x_inner)
                
                no_att_raw = no_att1 # 1: Attention, 0: Non-Attention (Thresholding 된 상태)
                no_att1 = 1 - no_att1 # 반전 -> 1: Non-Attention (여기에 노이즈 추가)
                
                # B) Register Hooks (Gradient Scaling)
                self.register_hooks(model, model_idx)
                
                # C) Add Noise to Non-Attention Regions
                noise_padding = torch.randn_like(x_inner_noatt)
                # 비관심 영역(no_att1)은 이미지 유지 + 관심 영역(no_att_raw)은 노이즈?
                # 원본 로직: x_inner_noatt * no_att1 + noise * no_att_raw
                # 즉, Attention 영역을 노이즈로 덮어버리거나 섞어서 모델을 혼란스럽게 함
                x_perturbed = x_inner_noatt * no_att1 + \
                              torch.clamp(noise_padding * no_att_raw, 0, 1)
                
                x_perturbed = torch.clamp(x_perturbed, 0, 1)
                x_perturbed.requires_grad = True
                
                # D) Gradient on Perturbed Image
                out_noatt = model(self.apply_transforms(x_perturbed))
                loss2 = F.cross_entropy(out_noatt, y)
                g2 = torch.autograd.grad(loss2, x_perturbed)[0]
                
                # Normalize & Accumulate
                g2_norm = g2 / (torch.mean(torch.abs(g2), dim=(1,2,3), keepdim=True) + 1e-12)
                grad_inner2 = 1.0 * grad_inner2 + g2_norm 
                
                # E) Combine Gradients (Ensemble Logic)
                # Meta-Train Grad(Attention 영역) + Meta-Test Grad(Non-Attention 영역)
                # 두 그래디언트를 마스크로 섞음
                grad_combined = 1.0 * grad_list_pre[k] * no_att_raw + 1.0 * grad_inner2 * no_att1
                
                grad_combined = grad_combined / (torch.mean(torch.abs(grad_combined), dim=(1,2,3), keepdim=True) + 1e-12)
                grad_inner_before = grad_inner_before + grad_combined
                
                # Update x_inner_noatt
                x_inner_noatt = x_inner_noatt + self.alpha * grad_inner2.sign()
                x_inner_noatt = self._clip_by_tensor(x_inner_noatt, image_min, image_max)
                
                noise_inner_global[k] = grad_inner_before.clone()
            
            # ==========================
            # 3. Final Update
            # ==========================
            grad_final = noise_inner_global[-1] # 마지막 단계의 누적 그래디언트 사용
            
            # Update Main Adversarial Image
            x_adv = x_adv + self.alpha * grad_final.sign()
            x_local = x_local + self.alpha * grad_final.sign()
            
            x_adv = self._clip_by_tensor(x_adv, image_min, image_max)
            x_local = self._clip_by_tensor(x_local, image_min, image_max)
            
            self.remove_hooks() # Clean up

        return x_adv