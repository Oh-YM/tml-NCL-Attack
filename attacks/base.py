# 변환(DI), 파라미터 조작(DPA), Gradient 추출

import torch
import torch.nn as nn
import torch.nn.functional as F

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

class BaseAttack:
    def __init__(self, fusion, eps=8/255, alpha=2/255, steps=10, decay=1.0):
        self.fusion = fusion
        self.eps = eps
        self.alpha = alpha
        self.steps = steps
        self.decay = decay
        self.device = fusion.device
        
        # 기본 기능 (Subclass에서 켜고 끌 수 있음)
        self.use_di = False
        self.di = DI_Transform(p=0.5)
        
        # DPA (Test-time Parameter Noise)
        self.use_dpa = False
        self.dpa_std = 0.001

    def apply_transforms(self, x):
        """Fusion에서 사용할 Input Transform (DI 등)"""
        if self.use_di:
            return self.di(x)
        return x

    def _augment_parameters(self, model):
        """DPA: 파라미터 노이즈"""
        backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                backup[name] = param.data.clone()
                noise = torch.randn_like(param.data) * self.dpa_std
                param.data.add_(noise)
        return backup

    def _restore_parameters(self, model, backup):
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.data = backup[name]

    def get_grad_from_model(self, model, x, y):
        """단일 모델 Gradient 추출 (DPA 포함, VMI는 Override)"""
        # 1. DPA Apply
        backup = None
        if self.use_dpa:
            backup = self._augment_parameters(model)

        # 2. Forward & Backward
        x_curr = x.detach().clone(); x_curr.requires_grad = True
        
        # Fusion(AdaEA) 등에서 이 apply_transforms를 호출하게 됨
        # 하지만 get_grad_from_model을 직접 호출하는 경우를 위해 여기서도 적용
        x_in = self.apply_transforms(x_curr)
        
        output = model(x_in)
        loss = F.cross_entropy(output, y)
        grad = torch.autograd.grad(loss, x_curr)[0]

        # 3. DPA Restore
        if self.use_dpa:
            self._restore_parameters(model, backup)
            
        return grad

    def run(self, x, y):
        raise NotImplementedError