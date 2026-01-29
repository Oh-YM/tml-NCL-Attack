import torch
import torch.nn as nn
import torch.nn.functional as F

class DI_Transform(nn.Module):
    def __init__(self, p=0.5, resize_rate=1.1, diversity_prob=0.5):
        super().__init__()
        self.p = p  # 이 값이 0.0이면 DI가 작동하지 않음
        self.resize_rate = resize_rate

    def forward(self, x):
        # 확률 체크: p가 0이거나 랜덤값이 p보다 크면 원본 반환
        if self.p == 0.0 or torch.rand(1).item() > self.p: 
            return x
            
        h, w = x.shape[-2], x.shape[-1]
        img_resize = int(h * self.resize_rate)
        
        # Resize range: [h, img_resize]
        rnd = torch.randint(h, img_resize, (1,)).item()
        
        # Resize
        resized_x = F.interpolate(x, size=(rnd, rnd), mode='bilinear', align_corners=False)
        
        # Padding
        h_rem = img_resize - rnd
        w_rem = img_resize - rnd
        pad_top = torch.randint(0, h_rem, (1,)).item()
        pad_bottom = h_rem - pad_top
        pad_left = torch.randint(0, w_rem, (1,)).item()
        pad_right = w_rem - pad_left
        
        padded = F.pad(resized_x, (pad_left, pad_right, pad_top, pad_bottom))
        
        # 다시 원래 크기로 줄이거나(Base), 그대로 쓰거나는 구현에 따라 다름.
        # 보통 DI는 Padded된 상태로 모델에 넣지만, 여기서는 원본 사이즈 유지를 위해 다시 Interpolate하거나
        # 224 크기로 Random Crop 하는 것이 일반적입니다.
        # 여기서는 가장 표준적인 "Resize to >224 then Random Crop back to 224" 대신
        # "Random Resize & Pad" 방식을 쓰되 출력 크기를 맞춥니다.
        
        return F.interpolate(padded, size=(h, w), mode='bilinear', align_corners=False)

class AttackBase:
    # [수정] prob 인자 추가 (기본값 0.0 -> DI 꺼둠)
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
        
        # [핵심] 외부에서 받은 prob로 DI 설정
        self.di = DI_Transform(p=prob)

    @property
    def model(self):
        return self._models

    def apply_transforms(self, x):
        return self.di(x)

    def get_grad_from_model(self, model, x, y):
        x_leaf = x.detach().clone()
        x_leaf.requires_grad = True
        
        # 여기서 DI가 적용됨 (prob가 0이면 적용 안 됨)
        x_in = self.apply_transforms(x_leaf)
        output = model(x_in)
        loss = F.cross_entropy(output, y)
        
        grad = torch.autograd.grad(loss, x_leaf)[0]
        return grad

    def forward(self, images, labels):
        raise NotImplementedError
    
    def run(self, images, labels):
        return self.forward(images, labels)