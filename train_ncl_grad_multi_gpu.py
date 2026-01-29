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
SIGMA = 0.5
SAVE_DIR = './checkpoints/imagenet/ncl'

# 메인 디바이스 (Loss 계산용)
MAIN_DEVICE = 'cuda:0' 

# --- 1. Unified Soft-Capacity NCL Loss ---
def unified_ncl_loss(grads, capacity_matrix, sigma=0.5):
    num_models = len(grads)
    grads_norm = F.normalize(grads, p=2, dim=1)
    sim_matrix = torch.mm(grads_norm, grads_norm.t())
    
    shield_term = 1.0 - torch.exp(-((1.0 - sim_matrix)**2) / (sigma**2))
    
    loss_matrix = sim_matrix * shield_term * capacity_matrix.to(MAIN_DEVICE)
    
    mask = 1.0 - torch.eye(num_models, device=MAIN_DEVICE)
    final_ncl_loss = (loss_matrix * mask).sum() / (num_models * (num_models - 1))
    return final_ncl_loss

# --- 2. 모델 로드 ---
def load_models_distributed():
    models = []
    configs = [
        ('resnet18.a1_in1k', 0.6, 'cuda:0'),
        ('inception_v3.tv_in1k', 1.0, 'cuda:1'),
        ('vit_tiny_patch16_224.augreg_in21k', 0.3, 'cuda:2'),
        ('deit_tiny_patch16_224.fb_in1k', 0.3, 'cuda:3')
    ]
    
    scores = []
    print(">>> Loading Models on Multi-GPUs...")
    
    for name, score, device in configs:
        print(f"    - {name} -> {device}")
        net = timm.create_model(name, pretrained=True, num_classes=1000)
        net.to(device)
        net.train()
        models.append(net)
        scores.append(score)
        
    scores_tensor = torch.tensor(scores, device=MAIN_DEVICE)
    capacity_matrix = torch.outer(scores_tensor, scores_tensor)
    
    return models, capacity_matrix, configs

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
    
    models, capacity_matrix, configs = load_models_distributed()
    
    all_params = []
    for m in models:
        all_params += list(m.parameters())
    optimizer = optim.AdamW(all_params, lr=LR, weight_decay=1e-4)
    criterion_ce = nn.CrossEntropyLoss()

    print(f">>> Start Multi-GPU Input-Grad NCL Training (Safe Attention Mode)...")
    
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
                device = configs[i][2]
                
                x_in = images.to(device).detach()
                x_in.requires_grad_(True)
                y_in = labels.to(device)
                
                # [핵심 수정] 이중 미분(Double Backward)을 위해
                # Flash Attention 등 최적화 커널을 끄고 순수 Math 모드로 실행
                try:
                    # PyTorch 2.0 이상
                    with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True):
                        out = model(x_in)
                        loss = criterion_ce(out, y_in)
                        grad = torch.autograd.grad(loss, x_in, create_graph=True)[0]
                except AttributeError:
                    # PyTorch 2.0 미만 (그냥 실행)
                    out = model(x_in)
                    loss = criterion_ce(out, y_in)
                    grad = torch.autograd.grad(loss, x_in, create_graph=True)[0]
                
                grads_list.append(grad.to(MAIN_DEVICE).view(images.size(0), -1))
                total_ce_loss += loss.to(MAIN_DEVICE)
            
            avg_ce_loss = total_ce_loss / len(models)
            
            # --- NCL Calculation ---
            grads_stack = torch.stack(grads_list)
            batch_ncl_loss = 0
            for k in range(images.size(0)):
                k_grads = grads_stack[:, k, :]
                batch_ncl_loss += unified_ncl_loss(k_grads, capacity_matrix, sigma=SIGMA)
            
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
        save_dict = {name: model.state_dict() for model, name, _ in zip(models, ['resnet18', 'inception_v3', 'vit_tiny', 'deit_tiny'], configs)}
        torch.save(save_dict, os.path.join(SAVE_DIR, f"ncl_grad_multi_epoch_{epoch+1}.pth"))

    print(">>> Training Complete. Saving final models...")
    
    file_names = ['ResNet-18_ncl.pth', 'Inception-v3_ncl.pth', 'ViT-Tiny_ncl.pth', 'DeiT-Tiny_ncl.pth']
    for i, fname in enumerate(file_names):
        torch.save(models[i].state_dict(), os.path.join(SAVE_DIR, fname))
        print(f"Saved {fname}")

if __name__ == '__main__':
    train()