import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from utils.helper import seed_everything
import timm
import os
import argparse
import wandb
from tqdm import tqdm

# --- Argument Parser ---
def get_args():
    parser = argparse.ArgumentParser()
    # 기본 하이퍼파라미터 (Transfer Learning 세팅 적용)
    parser.add_argument('--epochs', type=int, default=8, help='Full Fine-tuning Epochs')
    parser.add_argument('--lr', type=float, default=5e-5, help='Low learning rate for fine-tuning')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size per GPU')
    parser.add_argument('--num_classes', type=int, default=1000, help='Target dataset classes (e.g., 1000 for ImageNet-1K)')
    parser.add_argument('--save_dir', type=str, default='./weights_transfer', required=True)
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    
    # NCL 관련 파라미터
    parser.add_argument('--method', type=str, default='gaussian', choices=['hybrid', 'margin', 'soft_shield', 'gaussian'])
    parser.add_argument('--lambda_ncl', type=float, default=0.1, help='Target lambda after warm-up')
    parser.add_argument('--warmup_epochs', type=int, default=2, help='Epochs to keep lambda=0 for head initialization')
    parser.add_argument('--sigma', type=float, default=20.0, help='Sigma for Gaussian NCL (v2)')
    parser.add_argument('--tau', type=float, default=0.2, help='Tau for Margin')

    # 모니터링
    parser.add_argument('--wandb_project', type=str, default='G-NCL-Transfer', help='Wandb project name')
    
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

# --- Loss Function (Diversity 모니터링 추가) ---
def calc_loss_and_sims(grads_list, method, sigma, tau, device):
    # [B, M, D] 크기로 한 번에 스택 (for문 제거)
    grads = torch.stack(grads_list, dim=1) 
    B, M, D = grads.shape
    
    # 1. L2 정규화 및 코사인 유사도를 한 번의 행렬곱(BMM)으로 계산
    g_norm = F.normalize(grads, p=2, dim=2)
    sim_matrix = torch.bmm(g_norm, g_norm.transpose(1, 2)) 
    
    # 2. 대각선 마스킹 (1.0 제외)
    mask = 1.0 - torch.eye(M, device=device).unsqueeze(0) 
    
    # 3. Method별 NCL 페널티 계산
    if method == 'gaussian':
        loss_matrix = torch.exp(-sigma * (sim_matrix - 0.5)**2) * mask
    elif method == 'margin':
        loss_matrix = F.relu(sim_matrix - tau) * mask
        
    avg_loss = loss_matrix.sum() / (B * M * (M - 1))
    
    # 4. WandB 로깅용 데이터 추출
    off_diag_mask = ~torch.eye(M, dtype=torch.bool, device=device)
    batch_sims = sim_matrix[:, off_diag_mask].detach().cpu()
    
    return avg_loss, batch_sims

def main():
    args = get_args()
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    
    seed_everything(args.seed)
    print(f">>> Seed Fixed: {args.seed} (deterministic mode)")
    
    # Weights & Biases 초기화
    wandb.init(project=args.wandb_project, config=args)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_gpus = torch.cuda.device_count()
    print(f">>> Using {num_gpus} GPUs via DataParallel.")
    
    # 1. Load Models & Head Reset
    print(f">>> Loading Source Models & Resetting Classifier Heads...")
    
    # configs = [
    #     ('ResNet-18', 'resnet18.fb_swsl_ig1b_ft_in1k'),     # 10억장 인스타그램 데이터 (Meta SWSL)
    #     ('Inception-v3', 'adv_inception_v3'),               # 적대적 방어 학습 (Robust Features)
    #     ('ViT-Tiny', 'vit_tiny_patch16_224.augreg_in21k'),  # ImageNet-21K 데이터 (Google)
    #     ('DeiT-Tiny', 'deit_tiny_distilled_patch16_224')    # CNN 지식 증류 (Distillation)
    # ]
    
    # configs = [
    #     ('ResNet-18', 'resnet18'),         
    #     ('Inception-v3', 'inception_v3'),  
    #     ('ViT-Tiny', 'vit_tiny_patch16_224'), 
    #     ('DeiT-Tiny', 'deit_tiny_patch16_224') 
    # ]

    configs = [
        ('ResNet-18_1', 'resnet18'),         
        ('ResNet-18_2', 'resnet18'),  
        ('ResNet-18_3', 'resnet18'), 
        ('ResNet-18_4', 'resnet18') 
    ]
    
    models = []
    model_keys = []
    
    for key, timm_name in configs:
        # timm으로 모델 껍데기 생성 및 특수 가중치 로드
        model = timm.create_model(timm_name, pretrained=True)
        
        # Transfer Learning을 위한 분류기(Head) 무작위 초기화
        model.reset_classifier(args.num_classes)
        
        # 0.5 Norm 래퍼 적용
        if 'ViT-Tiny' in key:
            model = ViTNormalizationWrapper(model)
        else:
            model = NormalizationWrapper(model)
            
        # Multi-GPU DataParallel 래핑
        if num_gpus > 1:
            model = nn.DataParallel(model)
            
        model = model.to(device)
        model.train()
        
        models.append(model)
        model_keys.append(key)
        print(f"  - {key}: Pretrained Weights Loaded & Head Reset to {args.num_classes} classes.")
        
    # 2. Data Loader
    print(">>> Loading Target Dataset...")
    transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor()
    ])
    
    train_dataset = datasets.ImageFolder('./data/imagenet/train', transform=transform)
    # GPU 개수에 맞춘 Global Batch Size 적용
    global_batch_size = args.batch_size * max(1, num_gpus)
    train_loader = DataLoader( train_dataset, 
        batch_size=global_batch_size, 
        shuffle=True, 
        num_workers=16,           # 기존 8에서 16(혹은 그 이상)으로 상향
        pin_memory=True, 
        persistent_workers=True,  # 에폭이 바뀔 때 worker를 죽이지 않고 유지 (시간 단축)
        prefetch_factor=2         # 각 worker가 미리 가져올 배치 수
    )
    
    print(f"    Global Batch Size: {global_batch_size} | Total Images: {len(train_dataset)}")

    # 3. Training Setup
    optimizers = [optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4) for m in models]
    criterion_ce = nn.CrossEntropyLoss()
    
    resume_epoch = 0
    resume_dir = os.path.join(args.save_dir, f"epoch_{resume_epoch}")
    
    if os.path.exists(resume_dir):
        print(f"\n>>> 🔄 Resuming from Epoch {resume_epoch} checkpoints...")
        for i, key in enumerate(model_keys):
            fname = f"{key}_{args.method}_ep{resume_epoch}.pth"
            load_path = os.path.join(resume_dir, fname)
            checkpoint = torch.load(load_path, map_location=device)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                # 에폭 3 이후 파일: 모델과 옵티마이저 둘 다 불러오기
                models[i].module.model.load_state_dict(checkpoint['model_state_dict'])
                optimizers[i].load_state_dict(checkpoint['optimizer_state_dict'])
                print(f"    - Loaded Model & Optimizer: {fname}")
            else:
                # 에폭 2 파일: 모델 가중치만 불러오기
                models[i].module.model.load_state_dict(checkpoint)
                print(f"    - Loaded Model ONLY (Fresh Optimizer): {fname}")
    else:
        resume_epoch = 0 # 파일이 없으면 처음부터
        
    print(f"\n>>> Start Training ({args.epochs} Epochs)...")
    
    step = resume_epoch * len(train_loader)
    for epoch in range(resume_epoch, args.epochs):
        # [핵심] Lambda Warm-up: 초기 에폭에는 NCL을 끄고 CE 수렴 유도
        current_lambda = args.lambda_ncl if epoch >= args.warmup_epochs else 0.0
        print(f"\n[Epoch {epoch+1}/{args.epochs}] Current Lambda: {current_lambda:.4f}")
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            grads_list = []
            loss_ce_total = 0
            
            for opt in optimizers: opt.zero_grad()
                
            for i, model in enumerate(models):
                x = images.detach().requires_grad_(True)
                
                # [수정] context manager를 더 확실하게 사용
                with torch.backends.cuda.sdp_kernel(enable_flash=False, 
                                                    enable_mem_efficient=False, 
                                                    enable_math=True):
                    out = model(x)
                    if isinstance(out, tuple): 
                        out = out[0]
                    loss = criterion_ce(out, labels)
                
                # grad 계산은 context 밖에서 해도 되지만, 
                # 위에서 Math backend로 생성된 그래프 위에서 돌아가야 합니다.
                g = torch.autograd.grad(loss, x, create_graph=True)[0]
                
                grads_list.append(g.view(images.size(0), -1))
                loss_ce_total += loss
            
            # Loss Calculation
            ce_loss = loss_ce_total / len(models)
            ncl_loss, batch_sims = calc_loss_and_sims(grads_list, args.method, args.sigma, args.tau, device)
            
            scaled_ncl_loss = current_lambda * ncl_loss
            total_loss = ce_loss + scaled_ncl_loss
            total_loss.backward()
            
            # Gradient Clipping (안정성 확보)
            for m in models:
                torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=1.0)
            
            for opt in optimizers: opt.step()
            
            # [수정] 10스텝에 한 번만 CPU로 값을 가져와서 기록 및 출력
            if step % 10 == 0:
                loss_ratio = (scaled_ncl_loss / ce_loss).item() if ce_loss.item() > 0 else 0.0
                
                wandb.log({
                    "Train/CE_Loss": ce_loss.item(),
                    "Train/NCL_Loss_Raw": ncl_loss.item(),
                    "Train/NCL_Loss_Scaled": scaled_ncl_loss.item(),
                    "Train/Loss_Ratio (NCL/CE)": loss_ratio,
                    "Diversity/Cosine_Sim_Mean": batch_sims.mean().item(),
                    "Epoch": epoch + 1
                }, step=step)
                
                # 진행 바(tqdm) 업데이트도 10번에 한 번만!
                pbar.set_postfix({'CE': f"{ce_loss.item():.2f}", 'NCL': f"{scaled_ncl_loss.item():.4f}"})
                
            step += 1
            
        # 4. Save Checkpoints Per Epoch
        epoch_save_dir = os.path.join(args.save_dir, f"epoch_{epoch+1}")
        os.makedirs(epoch_save_dir, exist_ok=True)
        
        for i, model in enumerate(models):
            key = model_keys[i]
            fname = f"{key}_{args.method}_ep{epoch+1}.pth"
            save_path = os.path.join(epoch_save_dir, fname)
            
            # [핵심 수정] 모델 가중치와 옵티마이저 상태를 하나의 딕셔너리로 묶어서 저장!
            checkpoint = {
                'model_state_dict': model.module.model.state_dict(),
                'optimizer_state_dict': optimizers[i].state_dict()
            }
            torch.save(checkpoint, save_path)
            
        print(f"\n[Epoch {epoch+1}] Checkpoint & Optimizer saved at: {epoch_save_dir}")
            

    wandb.finish()

if __name__ == "__main__":
    main()