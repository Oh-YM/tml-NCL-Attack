import torch
import torch.nn.functional as F
import numpy as np
import random
import functools
from torchvision.transforms import functional as TFF
from .base import BaseAttack

# --- 1. OPS 핵심 변환 연산자 (제공해주신 코드 원본) ---
def vertical_shift(x):
    _, _, w, _ = x.shape
    step = np.random.randint(low=0, high=w, dtype=np.int32)
    return x.roll(step, dims=2)

def horizontal_shift(x):
    _, _, _, h = x.shape
    step = np.random.randint(low=0, high=h, dtype=np.int32)
    return x.roll(step, dims=3)

def vertical_flip(x):
    return x.flip(dims=(2,))

def horizontal_flip(x):
    return x.flip(dims=(3,))

class Scaling:
    def __init__(self, scale):
        self.scale = scale
    def __call__(self, x):
        return x / self.scale

class Rotate:
    def __init__(self, angle):
        self.angle = angle
    def __call__(self, x):
        return TFF.rotate(img=x, angle=self.angle)

class Dim:
    def __init__(self, resize_rate=1.1, diversity_prob=0.5):
        self.resize_rate = resize_rate
        self.diversity_prob = diversity_prob
    def __call__(self, x):
        # if torch.rand(1) > self.diversity_prob: return x (원본 주석 처리됨)
        img_size = x.shape[-1]
        img_resize = int(img_size * self.resize_rate)
        rnd = torch.randint(low=min(img_size, img_resize), high=max(img_size, img_resize), size=(1,), dtype=torch.int32)
        rescaled = F.interpolate(x, size=[rnd, rnd], mode='bilinear', align_corners=False)
        
        h_rem = img_resize - rnd; w_rem = img_resize - rnd
        pad_top = torch.randint(low=0, high=h_rem.item(), size=(1,), dtype=torch.int32)
        pad_bottom = h_rem - pad_top
        pad_left = torch.randint(low=0, high=w_rem.item(), size=(1,), dtype=torch.int32)
        pad_right = w_rem - pad_left
        
        padded = F.pad(rescaled, [pad_left.item(), pad_right.item(), pad_top.item(), pad_bottom.item()], value=0)
        return F.interpolate(padded, size=[img_size, img_size], mode='bilinear', align_corners=False)

def identity(x): return x

# --- 2. OPS 공격 클래스 (Refactored) ---
class OPS(BaseAttack):
    def __init__(self, fusion, eps=16/255, alpha=1.6/255, steps=10, decay=1.0, 
                 num_sample_neighbor=10, num_sample_operator=20, beta=2.0, **kwargs):
        super().__init__(fusion, eps=eps, alpha=alpha, steps=steps, decay=decay)
        
        self.num_sample_neighbor = num_sample_neighbor
        self.num_sample_operator = num_sample_operator
        self.beta = beta
        
        self.sample_levels = range(2, 5)
        self.sample_ratios = np.arange(0., 1.5, 0.25) + 0.25
        
        # ★ 핵심 수정: 찾아주신 "완전체" 연산자 리스트 적용 ★
        self.basic_ops = [
            identity, vertical_flip, horizontal_flip, vertical_shift, horizontal_shift,
            Rotate(5), Rotate(-5), Rotate(15), Rotate(-15), Rotate(45), Rotate(-45), Rotate(90), Rotate(-90), Rotate(180),
            Scaling(2), Scaling(3), Scaling(4), Scaling(5), Scaling(6), Scaling(7), Scaling(8),
            Dim(1.1), Dim(1.3), Dim(1.5), Dim(1.7), Dim(1.9), Dim(2.1), Dim(2.3), Dim(2.5), Dim(2.7), Dim(2.9),
        ]
        
        self.op_list = []
        self.eps_list = []
        self.method = 'OPS'

    def get_new_ops(self, k=2):
        sel_ops = random.choices(self.basic_ops, k=k)
        new_op = lambda x: x
        new_op = functools.reduce(lambda f, g: lambda x: f(g(x)), sel_ops, new_op)
        return new_op

    def init_op_list(self):
        self.op_list = []
        for level in self.sample_levels:
            if level == 1:
                self.op_list.append(self.basic_ops.copy())
            else:
                for _ in range(len(self.basic_ops)): 
                    self.op_list.append(self.get_new_ops(k=level))

    def init_eps_list(self, delta):
        self.eps_list = []
        for radius in self.sample_ratios:
            r = self.beta * self.eps * radius
            shape = (self.num_sample_neighbor, *delta.shape[1:])
            noise = torch.zeros(shape).uniform_(-r, r).to(self.device)
            self.eps_list.extend(noise)

    def run(self, x, y):
        x_adv = x.clone().detach()
        momentum = torch.zeros_like(x)
        delta = torch.zeros_like(x)

        for _ in range(self.steps):
            self.init_op_list()
            self.init_eps_list(delta)

            grad_accum = torch.zeros_like(x)
            
            # Perturbation Sampling
            eps_tensor_pool = torch.stack(self.eps_list) if isinstance(self.eps_list, list) else self.eps_list
            indices = torch.randperm(len(eps_tensor_pool))[:self.num_sample_neighbor]
            selected_eps = eps_tensor_pool[indices]

            for eps in selected_eps:
                x_near = x_adv + eps # x_near는 (Batch, C, H, W)
                
                # Operator Sampling
                selected_ops = random.sample(self.op_list, min(self.num_sample_operator, len(self.op_list)))
                
                for op in selected_ops:
                    # ★ 중요: WA-S-SVRE 등 Fusion 모듈을 통해 Gradient 계산 ★
                    # 원본 코드(self.get_grad) 대신 self.fusion... 호출
                    # op(x_near)를 수행하여 변형된 이미지의 Gradient를 앙상블로부터 얻음
                    grad = self.fusion.get_aggregated_grad(op(x_near), y, self)
                    grad_accum += grad

            # Averaging
            grad_avg = grad_accum / (len(selected_eps) * len(selected_ops))

            # Momentum & Update
            grad_avg = grad_avg / (grad_avg.abs().mean(dim=(1,2,3), keepdim=True) + 1e-12)
            momentum = self.decay * momentum + grad_avg
            
            x_adv = x_adv + self.alpha * momentum.sign()
            x_adv = torch.clamp(x_adv, x - self.eps, x + self.eps)
            x_adv = torch.clamp(x_adv, 0, 1)
            
            delta = x_adv - x

        return x_adv