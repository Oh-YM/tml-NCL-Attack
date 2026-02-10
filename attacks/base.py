import torch
import torch.nn as nn
import torch.nn.functional as F

class DI_Transform(nn.Module):
    """
    Standard Input Diversity (DI) Transformation
    - Resize to random size in [min_size, input_size]
    - Pad back to input_size with random offset
    """
    def __init__(self, p=0.5, resize_rate=0.9):
        super().__init__()
        self.p = p
        self.resize_rate = resize_rate # 보통 0.9 (1.0 ~ 0.9 사이로 리사이즈)

    def forward(self, x):
        # DI 확률 체크 (p=0.0이면 원본 반환)
        if self.p == 0.0 or torch.rand(1).item() > self.p:
            return x

        B, C, H, W = x.shape
        
        # 1. 랜덤 사이즈 결정 (0.9*W ~ W 사이)
        # 예: 224일 경우 [201, 224] 사이의 랜덤 크기
        min_size = int(W * self.resize_rate)
        rnd = torch.randint(min_size, W + 1, (1,)).item()
        
        # 2. 이미지가 이미 rnd 크기라면 패딩 불필요 (드문 경우)
        if rnd == W:
            return x
            
        # 3. Resize (축소)
        # align_corners=False가 표준입니다.
        resized_x = F.interpolate(x, size=(rnd, rnd), mode='bilinear', align_corners=False)
        
        # 4. Padding (다시 W로 복구)
        # 남은 공간(W - rnd)을 상하좌우 랜덤하게 배분
        h_rem = H - rnd
        w_rem = W - rnd
        
        pad_left = torch.randint(0, w_rem + 1, (1,)).item()
        pad_right = w_rem - pad_left
        pad_top = torch.randint(0, h_rem + 1, (1,)).item()
        pad_bottom = h_rem - pad_top
        
        # F.pad 순서: (left, right, top, bottom)
        padded = F.pad(resized_x, (pad_left, pad_right, pad_top, pad_bottom), value=0.0)
        
        return padded

class AttackBase:
    # prob 인자 유지 (DI 제어용)
    def __init__(self, model_or_fusion, eps=8/255, alpha=2/255, steps=10, decay=1.0, prob=0.0):
        # 1. 모델 리스트 관리
        if hasattr(model_or_fusion, 'models'): # Fusion 객체
            self.fusion = model_or_fusion
            self._models = self.fusion.models
            self.device = self.fusion.device
        else: # List or Single Model
            self.fusion = None
            self._models = model_or_fusion if isinstance(model_or_fusion, list) else [model_or_fusion]
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        self.eps = eps
        self.alpha = alpha
        self.steps = steps
        self.decay = decay
        self.method = self.__class__.__name__
        
        # DI 설정 (prob가 0.0이면 DI 비활성)
        self.di = DI_Transform(p=prob)

    @property
    def model(self):
        return self._models

    def apply_transforms(self, x):
        return self.di(x)

    def get_grad_from_model(self, model, x, y):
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

# [중요] 옛날 코드(gra.py 등)와의 호환성을 위해 이름 추가
BaseAttack = AttackBase