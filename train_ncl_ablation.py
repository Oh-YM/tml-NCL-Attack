import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
import os
import argparse
from tqdm import tqdm

# --- 설정 ---
BATCH_SIZE = 32
LR = 1e-4
EPOCHS = 5
LAMBDA_NCL = 2.0
MAIN_DEVICE = 'cuda:0' 

# --- Argument Parser ---
def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, required=True, choices=['shield', 'capacity'], 
                        help='Choose ablation mode: shield only or capacity only')
    return parser.parse_args()

# --- Capacity Matrix 정의 (Capacity Only 모드용) ---
# 0:Res18, 1:IncV3 (Strong CNN) / 2:ViT, 3:DeiT (Weak Transformer)
# Strong끼리는 강하게(1.5), Weak끼리는 약하게(0.5), 섞이면 중간(1.0)
CAPACITY_MATRIX = torch.tensor([
    [1.5, 1.5, 1.0, 1.0],
    [1.5, 1.5, 1.0, 1.0],
    [1.0, 1.0, 0.5, 0.5],
    [1.0, 1.0, 0.5, 0.5]
]).to(MAIN_DEVICE)

# --- Ablation NCL Loss ---
def ablation_ncl_loss(grads, mode):
    num_models = len(grads)
    
    # 1. Normalize
    grads_norm = F.normalize(grads, p=2, dim=1)
    
    # 2. Cosine Similarity (0~1 Range로 변환 안 함, 그냥 -1~1 사용)
    # 일반적인 NCL은 Cos Sim을 줄이는 것이 목표 (최소화)
    sim_matrix = torch.mm(grads_norm, grads_norm.t())
    
    loss_matrix = sim_matrix
    
    # --- [Mode 1] Soft Shield Only ---
    if mode == 'shield':
        # 유사도가 1에 가까우면(0.95 이상) Loss를 0으로 만듦
        # Sigma=0.1 (좁은 범위)
        sigma = 0.1
        # Shield Term: 1일 때 0이 되고, 멀어지면 1이 됨
        shield = 1.0 - torch.exp(-((1.0 - sim_matrix)**2) / (sigma**2))
        loss_matrix = loss_matrix * shield

    # --- [Mode 2] Capacity Only ---
    elif mode == 'capacity':
        # 모델 체급에 따른 가중치 적용
        loss_matrix = loss_matrix * CAPACITY_MATRIX

    # 대각 성분(자기 자신) 제외 및 평균
    mask = 1.0 - torch.eye(num_models, device=MAIN_DEVICE)
    ncl_loss = (loss_matrix * mask).sum() / (num_models * (num_models - 1))
    
    return ncl_loss

# --- 모델 로드 ---
def load_models_distributed():
    models = []
    configs = [
        ('resnet18.a1_in1k', 'cuda:0'),
        ('inception_v3.tv_in1k', 'cuda:1'),
        ('vit_tiny_patch16_224.augreg_in21k', 'cuda:2'),
        ('deit_tiny_patch16_224.fb_in1k', 'cuda:3')
    ]
    print(">>> Loading Models...")
    for name, device in configs:
        net = timm.create_model(name, pretrained=True, num_classes=1000)
        net.to(device).train()
        models.append(net)
    return models, configs

def train():
    args = get_args()
    save_dir = f'./checkpoints/imagenet/ncl_{args.mode}_only'
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"=== Starting Training Mode: {args.mode.upper()} ONLY ===")
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    train_loader = DataLoader(datasets.ImageFolder('./data/imagenet/train', transform=transform), 
                              batch_size=BATCH_SIZE, shuffle=True, num_workers=8, pin_memory=True)
    
    models, configs = load_models_distributed()
    all_params = sum([list(m.parameters()) for m in models], [])
    optimizer = optim.AdamW(all_params, lr=LR, weight_decay=1e-4)
    criterion_ce = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} ({args.mode})")
        for images, labels in pbar:
            optimizer.zero_grad()
            grads_list = []
            total_ce = 0
            
            for i, model in enumerate(models):
                device = configs[i][1]
                x = images.to(device).detach().requires_grad_(True)
                y = labels.to(device)
                
                # [수정] SDPA 커널 강제 설정 (Flash/Efficient 끄고 Math만 켬)
                # 이렇게 해야 2차 미분(Double Backward)이 가능해짐
                try:
                    with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True):
                        out = model(x)
                        loss = criterion_ce(out, y)
                        g = torch.autograd.grad(loss, x, create_graph=True)[0]
                except AttributeError:
                    # 구버전 PyTorch 호환성 (sdp_kernel이 없는 경우 그냥 실행)
                    out = model(x)
                    loss = criterion_ce(out, y)
                    g = torch.autograd.grad(loss, x, create_graph=True)[0]
                
                grads_list.append(g.to(MAIN_DEVICE).view(images.size(0), -1))
                total_ce += loss.to(MAIN_DEVICE)
            
            avg_ce = total_ce / len(models)
            
            # Ablation Loss 호출
            grads_stack = torch.stack(grads_list)
            ncl_val = 0
            for k in range(images.size(0)):
                ncl_val += ablation_ncl_loss(grads_stack[:, k, :], args.mode)
            loss_ncl = ncl_val / images.size(0)
            
            loss_total = avg_ce + LAMBDA_NCL * loss_ncl
            loss_total.backward()
            optimizer.step()
            
            pbar.set_postfix({'CE': f"{avg_ce.item():.2f}", 'NCL': f"{loss_ncl.item():.2f}"})
            
        # 저장
        file_names = ['ResNet-18_ncl.pth', 'Inception-v3_ncl.pth', 'ViT-Tiny_ncl.pth', 'DeiT-Tiny_ncl.pth']
        for i, fname in enumerate(file_names):
            torch.save(models[i].state_dict(), os.path.join(save_dir, fname))
            
    print(f">>> {args.mode.upper()} Training Complete. Saved to {save_dir}")

if __name__ == '__main__':
    train()