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
BATCH_SIZE = 32    # GPU당 1개 모델이므로 배치 키워도 됨 (16 -> 32)
LR = 1e-4
EPOCHS = 5
LAMBDA_NCL = 2.0
SIGMA = 0.5
SAVE_DIR = './checkpoints/imagenet/ncl'

# 메인 디바이스 (Loss 계산용)
MAIN_DEVICE = 'cuda:0' 

# --- 1. Unified Soft-Capacity NCL Loss ---
def unified_ncl_loss(grads, capacity_matrix, sigma=0.5):
    # grads는 모두 MAIN_DEVICE에 모여있음
    num_models = len(grads)
    grads_norm = F.normalize(grads, p=2, dim=1)
    sim_matrix = torch.mm(grads_norm, grads_norm.t())
    
    shield_term = 1.0 - torch.exp(-((1.0 - sim_matrix)**2) / (sigma**2))
    
    # Capacity Matrix도 MAIN_DEVICE에 있어야 함
    loss_matrix = sim_matrix * shield_term * capacity_matrix.to(MAIN_DEVICE)
    
    mask = 1.0 - torch.eye(num_models, device=MAIN_DEVICE)
    final_ncl_loss = (loss_matrix * mask).sum() / (num_models * (num_models - 1))
    return final_ncl_loss

# --- 2. 모델 로드 (GPU 분산 배치) ---
def load_models_distributed():
    models = []
    # 모델별 할당할 GPU 지정
    configs = [
        # (모델명, Capacity점수, 할당GPU)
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
        net.to(device) # 각자 GPU로 이동
        net.train()
        models.append(net)
        scores.append(score)
        
    # Capacity Matrix 생성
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
    
    # 옵티마이저 (파라미터가 서로 다른 GPU에 있어도 PyTorch가 알아서 관리함)
    all_params = []
    for m in models:
        all_params += list(m.parameters())
    optimizer = optim.AdamW(all_params, lr=LR, weight_decay=1e-4)
    
    # CE Loss는 각 GPU에서 계산하거나 메인에서 해도 됨. 여기선 메인으로 모으는 방식 사용.
    criterion_ce = nn.CrossEntropyLoss()

    print(f">>> Start Multi-GPU Input-Grad NCL Training...")
    
    for epoch in range(EPOCHS):
        total_loss_avg = 0
        ce_loss_avg = 0
        ncl_loss_avg = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for images, labels in pbar:
            # images, labels는 일단 CPU에 있거나 cuda:0으로 옴
            
            optimizer.zero_grad()
            
            grads_list = []      # 각 모델의 Input Gradient (MAIN_DEVICE로 수집 예정)
            total_ce_loss = 0    # CE Loss 합 (MAIN_DEVICE)
            
            # --- Model Parallel Forward ---
            # 각 모델이 자기 GPU에서 연산 수행
            for i, model in enumerate(models):
                device = configs[i][2] # 해당 모델의 GPU
                
                # 1. 데이터를 해당 GPU로 복사
                # requires_grad=True는 해당 GPU에서 설정해야 함
                x_in = images.to(device).detach()
                x_in.requires_grad_(True)
                y_in = labels.to(device)
                
                # 2. Forward
                out = model(x_in)
                loss = criterion_ce(out, y_in)
                
                # 3. Input Gradient 계산 (Double Backprop 준비)
                # 여기서 create_graph=True가 메모리를 많이 먹지만, 
                # 모델당 GPU 1개를 독점하므로 충분히 감당 가능!
                grad = torch.autograd.grad(loss, x_in, create_graph=True)[0]
                
                # 4. 결과 수집 (Gather to MAIN_DEVICE)
                # to(MAIN_DEVICE)를 해도 미분 그래프(Computation Graph)는 연결 유지됨
                grads_list.append(grad.to(MAIN_DEVICE).view(images.size(0), -1))
                total_ce_loss += loss.to(MAIN_DEVICE)
            
            # 평균 CE Loss
            avg_ce_loss = total_ce_loss / len(models)
            
            # --- NCL Calculation (on MAIN_DEVICE) ---
            # 수집된 Gradient들로 NCL 계산
            # grads_stack: [Num_Models, Batch, Dim]
            grads_stack = torch.stack(grads_list)
            
            batch_ncl_loss = 0
            # 배치 내 각 이미지별로 NCL 계산
            for k in range(images.size(0)):
                k_grads = grads_stack[:, k, :]
                batch_ncl_loss += unified_ncl_loss(k_grads, capacity_matrix, sigma=SIGMA)
            
            loss_ncl = batch_ncl_loss / images.size(0)
            
            # Final Loss
            loss_total = avg_ce_loss + LAMBDA_NCL * loss_ncl
            
            # Backward (MAIN_DEVICE -> 각 GPU로 전파됨)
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
    
    # 최종 저장 (개별 파일)
    file_names = ['ResNet-18_ncl.pth', 'Inception-v3_ncl.pth', 'ViT-Tiny_ncl.pth', 'DeiT-Tiny_ncl.pth']
    for i, fname in enumerate(file_names):
        # 저장할 때는 CPU로 내려서 저장 (GPU 메모리 해제)
        torch.save(models[i].state_dict(), os.path.join(SAVE_DIR, fname))
        print(f"Saved {fname}")

if __name__ == '__main__':
    train()