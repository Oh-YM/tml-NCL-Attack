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

# --- Argument Parser ---
def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu_id', type=str, default='0')
    parser.add_argument('--method', type=str, required=True, choices=['soft_shield', 'margin'])
    parser.add_argument('--lambda_ncl', type=float, required=True, help='Weight for NCL loss (0.5, 1.0, 2.0)')
    parser.add_argument('--param_val', type=float, required=True, help='Sigma for Shield OR Tau for Margin')
    parser.add_argument('--save_dir', type=str, default='./checkpoints/tuning')
    return parser.parse_args()

# --- NCL Loss Logic ---
def calc_ncl_loss(grads, method, param_val, device):
    if isinstance(grads, list):
        grads = torch.stack(grads) # [M, B, D]
    
    grads = grads.permute(1, 0, 2) # [B, M, D]
    batch_size = grads.size(0)
    num_models = grads.size(1)
    
    loss_sum = 0
    for b in range(batch_size):
        g = grads[b]
        g_norm = F.normalize(g, p=2, dim=1)
        sim_matrix = torch.mm(g_norm, g_norm.t()) # [-1, 1]
        
        mask = 1.0 - torch.eye(num_models, device=device)
        sim_masked = sim_matrix * mask
        
        if method == 'soft_shield':
            sigma = param_val
            # Shield: 유사도가 1에 가까우면 Loss 삭제
            shield = 1.0 - torch.exp(-((1.0 - sim_matrix)**2) / (sigma**2))
            current_loss = sim_masked * shield

        elif method == 'margin':
            tau = param_val
            # Margin: 유사도가 tau보다 클 때만 패널티
            current_loss = F.relu(sim_masked - tau)
            
        loss_sum += current_loss.sum() / (num_models * (num_models - 1))
        
    return loss_sum / batch_size

# --- Training Loop ---
def train():
    args = get_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 저장 경로: e.g., checkpoints/tuning/shield_L0.5_S0.1
    tag = "S" if args.method == "soft_shield" else "T"
    exp_name = f"{args.method}_L{args.lambda_ncl}_{tag}{args.param_val}"
    save_path = os.path.join(args.save_dir, exp_name)
    os.makedirs(save_path, exist_ok=True)
    
    print(f"=== Tuning: {exp_name} (GPU {args.gpu_id}) ===")
    
    # Models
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
    
    # [중요] RandomResizedCrop 포함 (Input Diversity)
    transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_loader = DataLoader(datasets.ImageFolder('./data/imagenet/train', transform=transform), 
                              batch_size=32, shuffle=True, num_workers=8, pin_memory=True)
    
    EPOCHS = 3 # 튜닝용 빠른 실행 (필요시 5로 수정)
    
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
                # SDPA Off for double backward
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
            ncl_loss = calc_ncl_loss(grads_list, args.method, args.param_val, device)
            
            total_loss = ce_loss + args.lambda_ncl * ncl_loss
            total_loss.backward()
            optimizer.step()
            
            avg_ce += ce_loss.item()
            avg_ncl += ncl_loss.item()
            pbar.set_postfix({'CE': f"{ce_loss.item():.2f}", 'NCL': f"{ncl_loss.item():.4f}"})
            
    # Save
    fnames = ['ResNet-18_ncl.pth', 'Inception-v3_ncl.pth', 'ViT-Tiny_ncl.pth', 'DeiT-Tiny_ncl.pth']
    for i, fname in enumerate(fnames):
        torch.save(models[i].state_dict(), os.path.join(save_path, fname))
    print(f"✅ Saved: {save_path}")

if __name__ == '__main__':
    train()