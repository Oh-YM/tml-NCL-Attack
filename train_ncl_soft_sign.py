import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
import os
from tqdm import tqdm

# --- 설정 ---
BATCH_SIZE = 32
LR = 1e-4
EPOCHS = 5
LAMBDA_NCL = 2.0
SIGN_SCALE = 1000.0  # tanh 기울기 (클수록 sign 함수에 가까워짐)
SAVE_DIR = './checkpoints/imagenet/ncl_soft_sign'

# 메인 디바이스 (Loss 계산용)
MAIN_DEVICE = 'cuda:0' 

# --- 1. Soft-Sign NCL Loss (New) ---
def soft_sign_ncl_loss(grads, scale=1000.0):
    """
    Input Grad에 Soft-Sign(tanh)을 적용하여 방향성 위주로 다양성을 추구함.
    Shielding이나 Capacity 없이 순수하게 방향만 다르게 만듦.
    """
    num_models = len(grads)
    
    # 1. Soft-Sign 적용 (Magnitude 무시, Sign 근사)
    # 값이 -1 또는 1로 수렴하도록 scale을 곱함
    grads_soft = torch.tanh(grads * scale)
    
    # 2. Normalize (방향 벡터화)
    grads_norm = F.normalize(grads_soft, p=2, dim=1)
    
    # 3. 코사인 유사도 계산
    sim_matrix = torch.mm(grads_norm, grads_norm.t()) # Range [-1, 1]
    
    # 4. 평균 NCL Loss (Off-diagonal)
    # Shield나 Capacity 없이 단순 평균
    mask = 1.0 - torch.eye(num_models, device=MAIN_DEVICE)
    ncl_loss = (sim_matrix * mask).sum() / (num_models * (num_models - 1))
    
    return ncl_loss

# --- 2. 모델 로드 (GPU 분산) ---
def load_models_distributed():
    models = []
    # (모델명, 할당GPU) - Capacity 점수 제외됨
    configs = [
        ('resnet18.a1_in1k', 'cuda:0'),
        ('inception_v3.tv_in1k', 'cuda:1'),
        ('vit_tiny_patch16_224.augreg_in21k', 'cuda:2'),
        ('deit_tiny_patch16_224.fb_in1k', 'cuda:3')
    ]
    
    print(">>> Loading Models on Multi-GPUs (Soft-Sign Experiment)...")
    
    for name, device in configs:
        print(f"    - {name} -> {device}")
        net = timm.create_model(name, pretrained=True, num_classes=1000)
        net.to(device)
        net.train()
        models.append(net)
        
    return models, configs

# --- 3. 학습 루프 ---
def train():
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = datasets.ImageFolder('./data/imagenet/train', transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=8, pin_memory=True)
    
    models, configs = load_models_distributed()
    
    all_params = []
    for m in models:
        all_params += list(m.parameters())
    optimizer = optim.AdamW(all_params, lr=LR, weight_decay=1e-4)
    criterion_ce = nn.CrossEntropyLoss()

    print(f">>> Start Soft-Sign Grad NCL Training (Scale={SIGN_SCALE})...")
    
    for epoch in range(EPOCHS):
        total_loss_avg = 0
        ce_loss_avg = 0
        ncl_loss_avg = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for images, labels in pbar:
            optimizer.zero_grad()
            
            grads_list = []
            total_ce_loss = 0
            
            # --- Model Parallel Forward ---
            for i, model in enumerate(models):
                device = configs[i][1]
                
                x_in = images.to(device).detach()
                x_in.requires_grad_(True)
                y_in = labels.to(device)
                
                # Attention Fix (SDP Kernel Off)
                try:
                    with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True):
                        out = model(x_in)
                        loss = criterion_ce(out, y_in)
                        grad = torch.autograd.grad(loss, x_in, create_graph=True)[0]
                except AttributeError:
                    out = model(x_in)
                    loss = criterion_ce(out, y_in)
                    grad = torch.autograd.grad(loss, x_in, create_graph=True)[0]
                
                grads_list.append(grad.to(MAIN_DEVICE).view(images.size(0), -1))
                total_ce_loss += loss.to(MAIN_DEVICE)
            
            avg_ce_loss = total_ce_loss / len(models)
            
            # --- Soft-Sign NCL Calculation ---
            grads_stack = torch.stack(grads_list)
            batch_ncl_loss = 0
            for k in range(images.size(0)):
                k_grads = grads_stack[:, k, :]
                # Shield, Capacity 없이 Soft-Sign만 적용
                batch_ncl_loss += soft_sign_ncl_loss(k_grads, scale=SIGN_SCALE)
            
            loss_ncl = batch_ncl_loss / images.size(0)
            
            # Final Loss
            loss_total = avg_ce_loss + LAMBDA_NCL * loss_ncl
            
            loss_total.backward()
            optimizer.step()
            
            # Logging
            total_loss_avg += loss_total.item()
            ce_loss_avg += avg_ce_loss.item()
            ncl_loss_avg += loss_ncl.item()
            
            pbar.set_postfix({'CE': f"{avg_ce_loss.item():.2f}", 'NCL': f"{loss_ncl.item():.2f}"})
            
        print(f"Epoch {epoch+1} Done. Avg Loss: {total_loss_avg/len(train_loader):.4f}")
        
        # 중간 저장
        save_dict = {
            'resnet18': models[0].state_dict(),
            'inception_v3': models[1].state_dict(),
            'vit_tiny': models[2].state_dict(),
            'deit_tiny': models[3].state_dict()
        }
        torch.save(save_dict, os.path.join(SAVE_DIR, f"ncl_soft_sign_epoch_{epoch+1}.pth"))

    print(">>> Training Complete. Saving final models...")
    
    # 최종 저장 (main.py 로딩용 이름으로 저장)
    file_names = ['ResNet-18_ncl.pth', 'Inception-v3_ncl.pth', 'ViT-Tiny_ncl.pth', 'DeiT-Tiny_ncl.pth']
    for i, fname in enumerate(file_names):
        # NCL 모델 폴더를 따로 관리
        torch.save(models[i].state_dict(), os.path.join(SAVE_DIR, fname))
        print(f"Saved {fname}")

if __name__ == '__main__':
    train()