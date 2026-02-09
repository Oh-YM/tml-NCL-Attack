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
import math

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu_id', type=str, default='0')
    parser.add_argument('--lambda_ncl', type=float, default=2.0)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--save_dir', type=str, default='./checkpoints/hybrid')
    
    # [수정] Loss 타입 선택 인자 추가
    parser.add_argument('--loss_type', type=str, default='hybrid', 
                        choices=['hybrid', 'sine', 'parabola', 'gaussian', 'beta'],
                        help='Choose the bell-shaped loss function type')

    # Hybrid & Gaussian 파라미터
    parser.add_argument('--sigma', type=float, default=1.0, 
                        help='Sigma for Hybrid Shield or k (width) for Gaussian')
    parser.add_argument('--tau', type=float, default=0.2, 
                        help='Tau for Hybrid Margin (only used in hybrid mode)')

    return parser.parse_args()

def calc_hybrid_ncl_loss(grads, loss_type, sigma, tau, device):
    # grads: [M, B, D] -> [B, M, D]
    if isinstance(grads, list):
        grads = torch.stack(grads)
    grads = grads.permute(1, 0, 2) 
    
    batch_size = grads.size(0)
    num_models = grads.size(1)
    
    loss_sum = 0
    for b in range(batch_size):
        g = grads[b]
        g_norm = F.normalize(g, p=2, dim=1)
        sim_matrix = torch.mm(g_norm, g_norm.t()) # [-1, 1]
        
        # 자기 자신과의 유사도(대각선)는 제외 (항상 1이므로)
        mask = 1.0 - torch.eye(num_models, device=device)
        sim_masked = sim_matrix * mask # [M, M]
        
        # 음수 유사도는 고려하지 않거나 0으로 처리 (문제 정의에 따라 다름, 여기선 0~1 가정)
        # 만약 -1~1 전체를 쓰고 싶다면 (sim_masked + 1) / 2 로 정규화 필요.
        # 기존 코드 맥락상 양수 유사도에 대한 페널티이므로, 음수는 0으로 클램핑하여 처리
        sim_pos = F.relu(sim_masked) 

        # --- [Loss Function Selection] ---
        if loss_type == 'hybrid':
            # 1. Margin (Tau)
            margin_term = F.relu(sim_pos - tau)
            # 2. Soft Shield (Sigma)
            shield_weight = 1.0 - torch.exp(-((1.0 - sim_matrix)**2) / (sigma**2))
            current_loss = margin_term * shield_weight

        elif loss_type == 'sine':
            # y = sin(pi * sim)
            # sim_pos가 1을 넘지 않도록 안전장치
            sim_clamped = torch.clamp(sim_pos, 0, 1)
            current_loss = torch.sin(math.pi * sim_clamped)

        elif loss_type == 'parabola':
            # y = 4 * sim * (1 - sim)
            sim_clamped = torch.clamp(sim_pos, 0, 1)
            current_loss = 4 * sim_clamped * (1 - sim_clamped)

        elif loss_type == 'gaussian':
            # y = exp(-k * (sim - 0.5)^2)
            # 여기서는 sigma를 k값(폭 파라미터)으로 사용합니다. (권장: 15~20)
            k = sigma if sigma > 0 else 20.0 
            current_loss = torch.exp(-k * (sim_pos - 0.5)**2)

        elif loss_type == 'beta':
            # y = 16 * sim^2 * (1-sim)^2  (최대값 1로 맞춤)
            sim_clamped = torch.clamp(sim_pos, 0, 1)
            current_loss = 16 * (sim_clamped**2) * ((1 - sim_clamped)**2)
            
        # 자기 자신 제외 마스킹 (Loss 계산 후 다시 한번 확실하게 0 처리)
        current_loss = current_loss * mask
        
        loss_sum += current_loss.sum() / (num_models * (num_models - 1))
        
    return loss_sum / batch_size

def train():
    args = get_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 실험 이름에 loss_type 포함
    if args.loss_type == 'hybrid':
        exp_name = f"{args.loss_type}_L{args.lambda_ncl}_S{args.sigma}_T{args.tau}"
    elif args.loss_type == 'gaussian':
        exp_name = f"{args.loss_type}_L{args.lambda_ncl}_K{args.sigma}" # Sigma를 K로 표기
    else:
        exp_name = f"{args.loss_type}_L{args.lambda_ncl}"

    if "Hybrid_" in os.path.basename(args.save_dir) or "sine" in args.save_dir: 
        save_path = args.save_dir
    else:
        save_path = os.path.join(args.save_dir, exp_name)
        
    os.makedirs(save_path, exist_ok=True)
    
    print(f"=== {args.loss_type.upper()} Training: {exp_name} ===")
    
    configs = [
        'resnet18.a1_in1k', 'inception_v3.tv_in1k',
        'vit_tiny_patch16_224.augreg_in21k', 'deit_tiny_patch16_224.fb_in1k'
    ]
    models = []
    for name in configs:
        net = timm.create_model(name, pretrained=True, num_classes=1000).to(device)
        net.train()
        models.append(net)
        
    optimizer = optim.AdamW(sum([list(m.parameters()) for m in models], []), lr=1e-4, weight_decay=1e-4)
    criterion_ce = nn.CrossEntropyLoss()
    
    transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_loader = DataLoader(datasets.ImageFolder('./data/imagenet/train', transform=transform), 
                              batch_size=args.batch_size, shuffle=True, num_workers=8, pin_memory=True)
    
    EPOCHS = 3 
    
    for epoch in range(EPOCHS):
        pbar = tqdm(train_loader, desc=f"Ep {epoch+1}/{EPOCHS}")
        avg_ce, avg_ncl = 0, 0
        
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            
            grads_list = []
            loss_ce_total = 0
            
            for model in models:
                x = images.detach().requires_grad_(True)
                try:
                    with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True):
                        out = model(x)
                        loss = criterion_ce(out, labels)
                        g = torch.autograd.grad(loss, x, create_graph=True)[0]
                except:
                     out = model(x)
                     loss = criterion_ce(out, labels)
                     g = torch.autograd.grad(loss, x, create_graph=True)[0]
                
                grads_list.append(g.view(images.size(0), -1))
                loss_ce_total += loss
            
            ce_loss = loss_ce_total / len(models)
            
            # [수정] loss_type 전달
            ncl_loss = calc_hybrid_ncl_loss(grads_list, args.loss_type, args.sigma, args.tau, device)
            
            total_loss = ce_loss + args.lambda_ncl * ncl_loss
            total_loss.backward()
            optimizer.step()
            
            avg_ce += ce_loss.item()
            avg_ncl += ncl_loss.item()
            pbar.set_postfix({'CE': f"{ce_loss.item():.2f}", 'NCL': f"{ncl_loss.item():.4f}"})
            
    fnames = ['ResNet-18_ncl.pth', 'Inception-v3_ncl.pth', 'ViT-Tiny_ncl.pth', 'DeiT-Tiny_ncl.pth']
    for i, fname in enumerate(fnames):
        torch.save(models[i].state_dict(), os.path.join(save_path, fname))
    print(f"✅ Saved {args.loss_type} Model: {save_path}")

if __name__ == '__main__':
    train()