import torch
import torch.nn.functional as F
import numpy as np
import random
import math
from typing import Any 
from .base import BaseAttack
from torchvision import transforms
from torch.nn import Dropout

# ==========================================
# [1] Helper Functions & Transform Classes
# (원본 l2t.py의 내용을 그대로 가져옴)
# ==========================================

softmax = torch.nn.Softmax(dim=0)

def select_op(op_params, num_ops):
    prob = softmax(op_params)
    op_ids = torch.multinomial(prob, num_ops, replacement=True).tolist()
    return op_ids

def trace_prob(op_params, op_ids):
    probs = softmax(op_params)
    tp = 1
    for idx in op_ids:
        tp = tp * probs[idx]
    return tp

def identity(x): return x

def vertical_shift(x):
    _, _, w, _ = x.shape
    step = np.random.randint(low = 0, high=w, dtype=np.int32)
    return x.roll(step, dims=2)

def horizontal_shift(x):
    _, _, _, h = x.shape
    step = np.random.randint(low = 0, high=h, dtype=np.int32)
    return x.roll(step, dims=3)

def vertical_flip(x): return x.flip(dims=(2,))
def horizontal_flip(x): return x.flip(dims=(3,))

def rotate45(x): return transforms.functional.rotate(img=x, angle=45)
def rotate135(x): return transforms.functional.rotate(img=x, angle=135)
def rotate90(x): return x.rot90(k=1, dims=(2,3))
def rotate180(x): return x.rot90(k=2, dims=(2,3))

def add_noise(x):
    return torch.clip(x + torch.zeros_like(x).uniform_(-16/255,16/255), 0, 1)

class rotate():
    def __init__(self, angle, num_scale) -> None:
        self.num_scale = num_scale
        self.angle = angle
    def __call__(self, x):
        return torch.cat([transforms.functional.rotate(img=x, angle=(self.angle / (2**i))) for i in range(self.num_scale)])

class sim():
    def __init__(self, num_copy) -> None: self.num_copy = num_copy
    def __call__(self, x): return torch.cat([x / (2**i) for i in range(self.num_copy)])

class dim():
    def __init__(self, resize_rate=1.1, diversity_prob=0.5) -> None:
        self.resize_rate = resize_rate
        self.diversity_prob = diversity_prob
    def __call__(self, x):
        img_size = x.shape[-1]
        img_resize = int(img_size * self.resize_rate)
        rnd = torch.randint(low=min(img_size, img_resize), high=max(img_size, img_resize), size=(1,), dtype=torch.int32)
        rescaled = F.interpolate(x, size=[rnd, rnd], mode='bilinear', align_corners=False)
        h_rem, w_rem = img_resize - rnd, img_resize - rnd
        pad_top = torch.randint(low=0, high=h_rem.item(), size=(1,), dtype=torch.int32)
        pad_left = torch.randint(low=0, high=w_rem.item(), size=(1,), dtype=torch.int32)
        padded = F.pad(rescaled, [pad_left.item(), w_rem - pad_left.item(), pad_top.item(), h_rem - pad_top.item()], value=0)
        return F.interpolate(padded, size=[img_size, img_size], mode='bilinear', align_corners=False)

class blockshuffle():
    def __init__(self, num_block=3, num_scale=10) -> None:
        self.num_block = num_block
        self.num_scale = num_scale
    def get_length(self, length):
        rand = np.random.uniform(size=self.num_block)
        rand_norm = np.round(rand/rand.sum()*length).astype(np.int32)
        rand_norm[rand_norm.argmax()] += length - rand_norm.sum()
        return tuple(rand_norm)
    def shuffle_single_dim(self, x, dim):
        lengths = self.get_length(x.size(dim))
        x_strips = list(x.split(lengths, dim=dim))
        random.shuffle(x_strips)
        return x_strips
    def shuffle(self, x):
        dims = [2,3]; random.shuffle(dims)
        x_strips = self.shuffle_single_dim(x, dims[0])
        return torch.cat([torch.cat(self.shuffle_single_dim(x_strip, dim=dims[1]), dim=dims[1]) for x_strip in x_strips], dim=dims[0])
    def __call__(self, x, **kwargs):
        return torch.cat([self.shuffle(x) for _ in range(self.num_scale)])

class admix():
    def __init__(self, num_admix=3, admix_strength=0.2, num_scale=3) -> None:
        self.num_scale, self.num_admix, self.admix_strength = num_scale, num_admix, admix_strength
    def __call__(self, x) -> Any:
        admix_images = torch.concat([(x + self.admix_strength * x[torch.randperm(x.size(0))].detach()) for _ in range(self.num_admix)], dim=0)
        return torch.concat([admix_images / (2 ** i) for i in range(self.num_scale)])

class ide():
    def __init__(self, dropout_prob=[0,0.1,0.2,0.3,0.4,0.5]) -> None: self.dropout_prob = dropout_prob
    def __call__(self, x): return torch.cat([Dropout(p=prob)(x)*(1-prob) for prob in self.dropout_prob])

class masked():
    def __init__(self, num_block, num_scale=5) -> None: self.num_block, self.num_scale = num_block, num_scale
    def blockmask(self, x, choice=-1):
        _, _, w, h = x.shape
        if w == h:
            step = w / self.num_block
            points = [round(step * i) for i in range(self.num_block + 1)]
        x_copy = x.clone()
        x_block, y_block = random.randint(0, self.num_block-1), random.randint(0, self.num_block-1)
        x_copy[:, :, points[x_block]:points[x_block+1], points[y_block]:points[y_block+1]] = 0
        return x_copy
    def __call__(self, x): return torch.cat([self.blockmask(x) for _ in range(self.num_scale)])

class ssm():
    def __init__(self, rho=0.5, num_spectrum=10): self.rho, self.num_spectrum, self.epsilon = rho, num_spectrum, 16/255
    def dct(self, x, norm=None):
        x_shape = x.shape
        N = x_shape[-1]
        x = x.contiguous().view(-1, N)
        v = torch.cat([x[:, ::2], x[:, 1::2].flip([1])], dim=1)
        Vc = torch.fft.fft(v)
        k = - torch.arange(N, dtype=x.dtype, device=x.device)[None, :] * np.pi / (2 * N)
        W_r, W_i = torch.cos(k), torch.sin(k)
        V = Vc.real * W_r - Vc.imag * W_i
        if norm == 'ortho':
            V[:, 0] /= np.sqrt(N) * 2
            V[:, 1:] /= np.sqrt(N / 2) * 2
        return 2 * V.view(*x_shape)
    
    def idct(self, X, norm=None):
        x_shape = X.shape
        N = x_shape[-1]
        X_v = X.contiguous().view(-1, x_shape[-1]) / 2
        if norm == 'ortho':
            X_v[:, 0] *= np.sqrt(N) * 2
            X_v[:, 1:] *= np.sqrt(N / 2) * 2
        k = torch.arange(x_shape[-1], dtype=X.dtype, device=X.device)[None, :] * np.pi / (2 * N)
        W_r, W_i = torch.cos(k), torch.sin(k)
        V_t_r = X_v
        V_t_i = torch.cat([X_v[:, :1] * 0, -X_v.flip([1])[:, :-1]], dim=1)
        V_r = V_t_r * W_r - V_t_i * W_i
        V_i = V_t_r * W_i + V_t_i * W_r
        V = torch.cat([V_r.unsqueeze(2), V_i.unsqueeze(2)], dim=2)
        tmp = torch.complex(real=V[:, :, 0], imag=V[:, :, 1])
        v = torch.fft.ifft(tmp)
        x = v.new_zeros(v.shape)
        x[:, ::2] += v[:, :N - (N // 2)]
        x[:, 1::2] += v.flip([1])[:, :N // 2]
        return x.view(*x_shape).real

    def dct_2d(self, x, norm=None):
        X1 = self.dct(x, norm=norm)
        X2 = self.dct(X1.transpose(-1, -2), norm=norm)
        return X2.transpose(-1, -2)

    def idct_2d(self, X, norm=None):
        x1 = self.idct(X, norm=norm)
        x2 = self.idct(x1.transpose(-1, -2), norm=norm)
        return x2.transpose(-1, -2)
    
    def __call__(self, x):
        x_idct = []
        for _ in range(self.num_spectrum):
            gauss = torch.randn(x.size()[0], 3, 224, 224) * self.epsilon
            gauss = gauss.to(x.device)
            x_dct = self.dct_2d(x + gauss).to(x.device)
            mask = (torch.rand_like(x) * 2 * self.rho + 1 - self.rho).to(x.device)
            x_idct.append(self.idct_2d(x_dct * mask))
        return torch.cat(x_idct)

class crop():
    def __init__(self, ratio,  num_scale=5) -> None: self.num_scale, self.ratio = num_scale, ratio
    def crop(self, x, ratio):
        width, height = int(x.shape[2]*ratio), int(x.shape[3]*ratio)
        left, top = (x.shape[2]-width)//2, (x.shape[3]-height)//2
        return transforms.functional.resized_crop(x, top, left, height, width, (224, 224))
    def __call__(self, x) -> Any:
        return torch.cat([self.crop(x, self.ratio+(1-self.ratio)*(i+1)/self.num_scale) for i in range(self.num_scale)])

class affine():
    def __init__(self, offset, num_scale=5) -> None: self.num_scale, self.offset = num_scale, offset
    def __call__(self, x):
        return torch.cat([transforms.functional.affine(img=x, angle=0, translate=[self.offset*(i+1)/self.num_scale]*2, scale=1, shear=0) for i in range(self.num_scale)])

# 원본의 op_list 정의 (전역 변수로 두지 않고 클래스 내에서 사용하지만, RWAug_Search를 위해 필요)
OP_LIST_GLOBAL = [
    identity, #0
    rotate(30,5), rotate(60,5), rotate(90,5), rotate(120,5), rotate(150,5),rotate(180,5),rotate(210,5),rotate(240,5),rotate(270,5),rotate(300,5), #1-10
    sim(1), sim(2), sim(3), sim(4), sim(5),sim(6),sim(7),sim(8),sim(9),sim(10), #11-20
    dim(1.1),dim(1.15),dim(1.2),dim(1.25),dim(1.3),dim(1.35),dim(1.4),dim(1.45),dim(1.5),dim(1.55), #21-30
    blockshuffle(3), blockshuffle(4), blockshuffle(5), blockshuffle(6), blockshuffle(7),blockshuffle(8),blockshuffle(9),blockshuffle(10),blockshuffle(11),blockshuffle(12), #31-40
    admix(1,0.2),admix(2,0.2),admix(3,0.2),admix(4,0.2),admix(5,0.2),admix(1,0.4),admix(2,0.4),admix(3,0.4),admix(4,0.4),admix(5,0.4), #41-50
    ide([0.1]), ide([0.1,0.2]), ide([0.1,0.2,0.3]), ide([0.1,0.2,0.3,0.4]), ide([0.1,0.2,0.3,0.4,0.5]),ide([0.2,0.3,0.4,0.5]), ide([0.1,0.3,0.4,0.5]), ide([0.1,0.2,0.4,0.5]), ide([0.1,0.2,0.3,0.5]), ide([0.1,0.2,0.3,0.4]), #51-60
    masked(2), masked(4), masked(6), masked(8), masked(10),masked(3), masked(5), masked(7), masked(9), masked(11), # 61-70
    ssm(0.2), ssm(0.4), ssm(0.5), ssm(0.6), ssm(0.8), ssm(0.1), ssm(0.3), ssm(0.7), ssm(0.9), # 71-80
    crop(0.1), crop(0.2), crop(0.3), crop(0.4), crop(0.5), crop(0.6), crop(0.7), crop(0.8), crop(0.9), # 81-90
    affine(0.5), affine(0.55), affine(0.6), affine(0.65), affine(0.7), affine(0.75), affine(0.8), affine(0.85), affine(0.9), # 91-100
]

# ==========================================
# [2] RWAug_Search Class (Modified for Op List)
# ==========================================
class RWAug_Search: 
    def __init__(self, n, idxs, op_list):
        self.n = n
        self.idxs = idxs      
        self.op_list = op_list # 외부에서 주입받도록 수정
    def __call__(self, img):
        for idx in self.idxs:
            img = self.op_list[idx](img)
        return img

# ==========================================
# [3] L2T Attack Class (Adapted for G-CRA)
# ==========================================
class L2T(BaseAttack):
    def __init__(self, fusion, eps=16/255, alpha=1.6/255, steps=10, decay=1.0, 
                 num_scale=3, **kwargs):
        super().__init__(fusion, eps=eps, alpha=alpha, steps=steps, decay=decay)
        self.num_scale = num_scale
        self.method = 'L2T'
        
        # 원본 op_list 사용
        self.op_list = OP_LIST_GLOBAL
        
        # 현재 선택된 Transform (Fusion 모듈과의 통신용)
        self.current_transform = identity

    def apply_transforms(self, x):
        """
        Fusion 모듈(G-CRA)이 Gradient 계산 시 호출하는 메서드.
        Policy에 의해 선택된 변환(current_transform)을 적용함.
        """
        return self.current_transform(x)

    def run(self, x, y):
        x_adv = x.clone().detach()
        momentum = torch.zeros_like(x)
        
        # L2T Hyperparams
        aug_length = len(self.op_list)
        ops_num = 2
        lr_aug = 0.01 # 원본 학습률 유지
        
        # Learnable Policy Parameter
        aug_param = torch.nn.Parameter(torch.zeros(aug_length, requires_grad=True, device=self.device))
        
        softmax = torch.nn.Softmax(dim=0)

        for _ in range(self.steps):
            # 1. Transform Search & Gradient Accumulation
            combined_grad = torch.zeros_like(x)
            
            aug_probs = []
            losses = [] 

            for i in range(self.num_scale):
                # A. Select Op based on Policy
                with torch.no_grad():
                    prob = softmax(aug_param)
                    op_ids = torch.multinomial(prob, ops_num, replacement=True).tolist()
                
                # Trace Prob (for Policy Gradient)
                tp = 1.0
                for idx in op_ids: tp *= prob[idx]
                aug_probs.append(tp)
                
                # B. Set Current Transform for Fusion
                self.current_transform = RWAug_Search(ops_num, op_ids, self.op_list)
                
                # C. Get Gradient via Fusion (G-CRA / AdaEA Logic)
                # Fusion 모듈이 내부적으로 apply_transforms()를 호출하여 변환된 이미지로 Gradient 계산
                grad_i = self.fusion.get_aggregated_grad(x_adv, y, self)
                combined_grad += grad_i / self.num_scale
                
                # D. Calculate Loss for Policy Update
                # Fusion 모듈 내의 모델들을 사용하여 평균 Loss 계산 (L2T Policy 업데이트용)
                # (Gradient만으로는 Policy Update 불가능, Loss 값이 필요함)
                with torch.no_grad():
                    x_trans = self.current_transform(x_adv)
                    total_loss = 0
                    for model in self.fusion.models:
                        out = model(x_trans)
                        # 원본 코드 로직: loss(logits, label.repeat(num_copy))
                        # 여기서는 Transform 자체가 배치를 늘릴 수 있으므로(num_copy 등), 타겟 라벨도 확장 필요
                        # 간단하게 평균 CrossEntropy 사용
                        if out.shape[0] != y.shape[0]:
                             # Transform이 배치를 늘린 경우 (예: sim, rotate 등)
                             n_repeats = out.shape[0] // y.shape[0]
                             y_expanded = y.repeat(n_repeats)
                             total_loss += F.cross_entropy(out, y_expanded)
                        else:
                             total_loss += F.cross_entropy(out, y)
                    
                    avg_loss = total_loss / len(self.fusion.models)
                    losses.append(avg_loss)

            # 2. Policy Update (Meta-Learning on aug_param)
            if len(losses) > 0:
                loss_stack = torch.stack(losses)
                prob_stack = torch.stack(aug_probs)
                
                # Gradient Ascent to find 'Hardest' Transform
                # L2T 원본 로직: aug_grad = grad(sum(prob * loss))
                aug_loss = torch.sum(prob_stack * loss_stack.detach()) / self.num_scale
                aug_grad = torch.autograd.grad(aug_loss, aug_param)[0]
                
                with torch.no_grad():
                    aug_param.data += lr_aug * aug_grad

            # 3. Image Update
            grad = combined_grad
            # Normalize
            grad = grad / (grad.abs().mean(dim=(1,2,3), keepdim=True) + 1e-12)
            
            # Momentum Update
            momentum = self.decay * momentum + grad
            x_adv = x_adv + self.alpha * momentum.sign()
            x_adv = torch.clamp(x_adv, x - self.eps, x + self.eps)
            x_adv = torch.clamp(x_adv, 0, 1)

        return x_adv