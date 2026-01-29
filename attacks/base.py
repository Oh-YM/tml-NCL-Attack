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

class AttackBase:
    def __init__(self, model_or_fusion, eps=8/255, alpha=2/255, steps=10, decay=1.0):
        # 1. 모델 리스트 관리 (Fusion이 있는 경우와 없는 경우 구분)
        if hasattr(model_or_fusion, 'models'): # Fusion 객체인 경우
            self.fusion = model_or_fusion
            self._models = self.fusion.models
            self.device = self.fusion.device
        else: # Standalone (SVRE 등)인 경우
            self.fusion = None
            self._models = model_or_fusion
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        self.eps = eps
        self.alpha = alpha
        self.steps = steps
        self.decay = decay
        
        # [핵심 수정 1] GCRA 등에서 참조할 method 이름 자동 설정
        self.method = self.__class__.__name__ 
        
        # DI Transform
        self.di = DI_Transform(p=0.5)

    # [핵심 수정 2] Fusion 클래스들이 'attack.model'로 접근할 수 있게 함
    @property
    def model(self):
        return self._models

    def apply_transforms(self, x):
        # Subclass에서 필요시 return self.di(x) 등으로 오버라이드 가능
        return x

    def get_grad_from_model(self, model, x, y):
        # [핵심 수정 3] Leaf Variable 에러 방지
        # 기존 그래프와 끊어진 새로운 Leaf Tensor 생성
        x_leaf = x.detach().clone()
        x_leaf.requires_grad = True
        
        x_in = self.apply_transforms(x_leaf)
        output = model(x_in)
        loss = F.cross_entropy(output, y)
        
        grad = torch.autograd.grad(loss, x_leaf)[0]
        return grad

    def forward(self, images, labels):
        raise NotImplementedError
    
    def run(self, images, labels):
        return self.forward(images, labels)

# 호환성 유지
BaseAttack = AttackBase