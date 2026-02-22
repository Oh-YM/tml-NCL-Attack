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
    parser.add_argument('--epochs', type=int, default=3) # [검증] train_ncl_hybrid.py와 동일 (3 Epochs)
    parser.add_argument('--lr', type=float, default=1e-4) # [검증] AdamW LR 1e-4
    parser.add_argument('--save_dir', type=str, required=True)
    
    # Method Selection
    parser.add_argument('--method', type=str, required=True, 
                        choices=['hybrid', 'margin', 'soft_shield', 'gaussian'])

    # Parameters
    parser.add_argument('--sigma', type=float, default=1.0, help='Sigma for Shield or k for Gaussian')
    parser.add_argument('--tau', type=float, default=0.2, help='Tau for Margin')

    return parser.parse_args()

# --- Normalization Wrappers ---
# (ViT-Tiny의 0.5 Norm 적용을 위해 Wrapper 유지)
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

# --- Loss Function (Logic Matched with train_ncl_hybrid.py) ---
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
        
        # Mask diagonal
        mask = 1.0 - torch.eye(num_models, device=device)
        sim_masked = sim_matrix * mask
        
        if method == 'hybrid':
            # [검증] train_ncl_hybrid.py 로직 100% 일치
            # 1. Margin
            margin_term = F.relu(sim_masked - tau)
            # 2. Shield (1 - exp(...))
            shield_weight = 1.0 - torch.exp(-((1.0 - sim_matrix)**2) / (sigma**2))
            
            # 3. Multiplication (곱셈 결합)
            current_loss = margin_term * shield_weight
            loss_sum += current_loss.sum() / (num_models * (num_models - 1))
            
        elif method == 'margin':
            loss_margin = F.relu(sim_masked - tau)
            loss_val = loss_margin.sum() / (num_models * (num_models - 1))
            loss_sum += loss_val
            
        elif method == 'soft_shield':
            shield = 1.0 - torch.exp(-((1.0 - sim_matrix)**2) / (sigma**2))
            current_loss = sim_masked * shield
            loss_sum += current_loss.sum() / (num_models * (num_models - 1))
            
        elif method == 'gaussian':
            # Gaussian NCL (v2 Logic: Center=0.5)
            k = sigma 
            loss_gauss = torch.exp(-k * ((sim_matrix - 0.5) ** 2))
            loss_val = loss_gauss.sum() / (num_models * (num_models - 1))
            loss_sum += loss_val

    return loss_sum / batch_size

def main():
    args = get_args()
    
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 1. Load Models
    print(f">>> Loading Source Models (Method: {args.method})...")
    # configs = [
    #     ('ResNet-18', 'resnet18.a1_in1k'), 
    #     ('Inception-v3', 'inception_v3.tv_in1k'),
    #     ('ViT-Tiny', 'vit_tiny_patch16_224.augreg_in21k_ft_in1k'), 
    #     ('DeiT-Tiny', 'deit_tiny_patch16_224.fb_in1k')
    # ]
    configs = [
        ('ResNet-18', 'resnet18'),         
        ('Inception-v3', 'inception_v3'),  
        ('ViT-Tiny', 'vit_tiny_patch16_224'), 
        ('DeiT-Tiny', 'deit_tiny_patch16_224') 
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
        
    # 2. Data Loader (Full ImageNet + Augmentation)
    print(">>> Loading Full ImageNet Training Set (with Augmentation)...")
    
    # [검증] train_ncl_hybrid.py와 동일한 Augmentation
    transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor()
        # Normalize는 Wrapper에서 처리하므로 여기서는 제외 (값의 범위는 [0, 1]로 유지)
    ])
    
    train_dataset = datasets.ImageFolder('./data/imagenet/train', transform=transform)
    # [검증] num_workers=8, pin_memory=True 동일
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, 
                              num_workers=8, pin_memory=True)
    
    print(f"    Total Images: {len(train_dataset)}")

    # 3. Training Setup
    # [검증] AdamW, LR=1e-4, Weight Decay=1e-4 동일
    optimizers = [optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4) for m in models]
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
            
    # 4. Save
    os.makedirs(args.save_dir, exist_ok=True)
    for i, model in enumerate(models):
        key = model_keys[i]
        fname = f"{key}_{args.method}_ncl.pth"
        save_path = os.path.join(args.save_dir, fname)
        torch.save(model.model.state_dict(), save_path)
        print(f"Saved: {save_path}")

if __name__ == "__main__":
    main()