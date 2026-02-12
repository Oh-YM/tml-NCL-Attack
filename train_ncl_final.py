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
    parser.add_argument('--lambda_ncl', type=float, default=0.5)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=5) 
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--save_dir', type=str, required=True)
    
    # Method Selection
    parser.add_argument('--method', type=str, required=True, 
                        choices=['hybrid', 'margin', 'soft_shield', 'gaussian'])

    # Parameters
    parser.add_argument('--sigma', type=float, default=1.0, help='Sigma for Shield or k for Gaussian')
    parser.add_argument('--tau', type=float, default=0.2, help='Tau for Margin')

    return parser.parse_args()

# --- Normalization Wrappers ---
class NormalizationWrapper(nn.Module):
    def __init__(self, model):
        super(NormalizationWrapper, self).__init__()
        self.model = model
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)

class ViTNormalizationWrapper(nn.Module):
    def __init__(self, model):
        super(ViTNormalizationWrapper, self).__init__()
        self.model = model
        self.register_buffer('mean', torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)

# --- Loss Function ---
def calc_loss(grads, method, sigma, tau, device):
    if isinstance(grads, list):
        grads = torch.stack(grads) # [M, B, D]
    grads = grads.permute(1, 0, 2) # [B, M, D]
    
    batch_size = grads.size(0)
    num_models = grads.size(1)
    
    loss_sum = 0
    for b in range(batch_size):
        g = grads[b] 
        g_norm = F.normalize(g, p=2, dim=1) 
        
        sim_matrix = torch.mm(g_norm, g_norm.t()) 
        
        mask = torch.eye(num_models, device=device).bool()
        sim_matrix.masked_fill_(mask, 0)
        
        if method == 'hybrid':
            loss_shield = torch.exp((sim_matrix - 1) ** 2 / (2 * sigma ** 2))
            loss_margin = F.relu(sim_matrix - tau)
            total_shield = loss_shield.sum() - num_models 
            total_margin = loss_margin.sum()
            loss_val = (total_shield + total_margin) / (num_models * (num_models - 1))
            loss_sum += loss_val
            
        elif method == 'margin':
            loss_margin = F.relu(sim_matrix - tau)
            loss_val = loss_margin.sum() / (num_models * (num_models - 1))
            loss_sum += loss_val
            
        elif method == 'soft_shield':
            loss_shield = torch.exp((sim_matrix - 1) ** 2 / (2 * sigma ** 2))
            total_shield = loss_shield.sum() - num_models
            loss_val = total_shield / (num_models * (num_models - 1))
            loss_sum += loss_val
            
        elif method == 'gaussian':
            k = sigma 
            loss_gauss = 1 - torch.exp(-k * (sim_matrix ** 2))
            loss_val = loss_gauss.sum() / (num_models * (num_models - 1))
            loss_sum += loss_val

    return loss_sum / batch_size

def main():
    args = get_args()
    
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Load Models
    print(f">>> Loading Source Models (Method: {args.method})...")
    configs = [
        ('ResNet-18', 'resnet18.a1_in1k'), 
        ('Inception-v3', 'inception_v3.tv_in1k'),
        ('ViT-Tiny', 'vit_tiny_patch16_224.augreg_in21k_ft_in1k'), 
        ('DeiT-Tiny', 'deit_tiny_patch16_224.fb_in1k')
    ]
    
    models = []
    model_keys = []
    
    for key, timm_name in configs:
        model = timm.create_model(timm_name, pretrained=True, num_classes=1000)
        
        if 'ViT-Tiny' in key:
            model = ViTNormalizationWrapper(model).to(device)
            print(f"  - {key}: Loaded 1k FT Model (0.5 Norm)")
        else:
            model = NormalizationWrapper(model).to(device)
            print(f"  - {key}: Loaded Standard Model")
            
        model.train()
        models.append(model)
        model_keys.append(key)
        
    # 2. Data Loader (Full ImageNet Training Set)
    # [수정] Train 데이터셋 전체 사용
    print(">>> Loading Full ImageNet Training Set...")
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor()
    ])
    
    # 전체 데이터셋 로드
    train_dataset = datasets.ImageFolder('./data/imagenet/train', transform=transform)
    
    # 전체 로더 생성 (shuffle=True)
    # 병렬 실행 시 CPU 부하를 고려하여 num_workers는 8로 설정 (시스템 사양에 따라 조절 가능)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, 
                              num_workers=8, pin_memory=True)
    
    print(f"    Total Images: {len(train_dataset)}")
    print(f"    Steps per Epoch: {len(train_loader)}")

    # 3. Training
    optimizers = [optim.Adam(m.parameters(), lr=args.lr) for m in models]
    criterion_ce = nn.CrossEntropyLoss()
    
    print(f"\n>>> Start Training ({args.epochs} Epochs, Lambda: {args.lambda_ncl})...")
    
    for epoch in range(args.epochs):
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            grads_list = []
            loss_ce_total = 0
            
            for opt in optimizers: opt.zero_grad()
            
            for i, model in enumerate(models):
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
            ncl_loss = calc_loss(grads_list, args.method, args.sigma, args.tau, device)
            
            total_loss = ce_loss + args.lambda_ncl * ncl_loss
            total_loss.backward()
            
            for opt in optimizers: opt.step()
            
            pbar.set_postfix({'CE': f"{ce_loss.item():.2f}", 'NCL': f"{ncl_loss.item():.4f}"})
            
    # 4. Save Checkpoints
    os.makedirs(args.save_dir, exist_ok=True)
    
    for i, model in enumerate(models):
        key = model_keys[i]
        fname = f"{key}_{args.method}_ncl.pth"
        save_path = os.path.join(args.save_dir, fname)
        torch.save(model.model.state_dict(), save_path)
        print(f"Saved: {save_path}")

if __name__ == "__main__":
    main()