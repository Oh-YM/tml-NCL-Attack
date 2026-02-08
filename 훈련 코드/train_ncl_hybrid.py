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

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu_id', type=str, default='0')
    # [핵심] Hybrid는 두 파라미터를 모두 받습니다.
    parser.add_argument('--lambda_ncl', type=float, default=2.0)
    parser.add_argument('--sigma', type=float, required=True, help='Soft Shield Sigma')
    parser.add_argument('--tau', type=float, required=True, help='Margin Tau')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--save_dir', type=str, default='./checkpoints/hybrid')
    return parser.parse_args()

def calc_hybrid_ncl_loss(grads, sigma, tau, device):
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
        
        mask = 1.0 - torch.eye(num_models, device=device)
        sim_masked = sim_matrix * mask
        
        # --- [Hybrid Logic] ---
        # 1. Margin 적용: ReLU(Sim - Tau) -> Tau보다 작은 유사도는 0으로 만듦
        margin_term = F.relu(sim_masked - tau)
        
        # 2. Soft Shield 적용: 1 - exp(...) -> 1에 가까운 유사도는 가중치를 0으로 만듦
        shield_weight = 1.0 - torch.exp(-((1.0 - sim_matrix)**2) / (sigma**2))
        
        # 3. 결합: 살아남은 Loss(Margin)에 보호막(Shield) 가중치를 곱함
        current_loss = margin_term * shield_weight
            
        loss_sum += current_loss.sum() / (num_models * (num_models - 1))
        
    return loss_sum / batch_size

def train():
    args = get_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 실험 이름 자동 생성
    exp_name = f"Hybrid_L{args.lambda_ncl}_S{args.sigma}_T{args.tau}"
    # save_dir가 입력받은 경로(예: checkpoints/hybrid_final/Hybrid_A...)라면 그대로 사용
    # 만약 기본값이면 exp_name을 붙임
    if "Hybrid_" in os.path.basename(args.save_dir): 
        save_path = args.save_dir
    else:
        save_path = os.path.join(args.save_dir, exp_name)
        
    os.makedirs(save_path, exist_ok=True)
    
    print(f"=== Hybrid Training: {exp_name} ===")
    
    # --- [검증 완료] 기존 세팅과 100% 일치 ---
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
    
    # Input Diversity (Augmentation) 유지
    transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_loader = DataLoader(datasets.ImageFolder('./data/imagenet/train', transform=transform), 
                              batch_size=args.batch_size, shuffle=True, num_workers=8, pin_memory=True)
    
    # [참고] 최종 성능을 뽑는 것이므로 Epoch를 5로 늘려도 되지만, 
    # 빠른 비교를 위해 3으로 유지하려면 그대로 두셔도 됩니다. (여기선 3으로 설정)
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
                # SDPA Off (안전 장치)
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
            
            # Hybrid Loss 호출
            ncl_loss = calc_hybrid_ncl_loss(grads_list, args.sigma, args.tau, device)
            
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
    print(f"✅ Saved Hybrid Model: {save_path}")

if __name__ == '__main__':
    train()