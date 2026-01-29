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
LAMBDA_NCL = 0.5 

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, required=True, help='ImageNet Root Dir')
    parser.add_argument('--save_path', type=str, default='./checkpoints/imagenet/ncl')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=64) 
    parser.add_argument('--lr', type=float, default=0.00001)
    return parser.parse_args()

class NormalizationWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)

def main():
    args = get_args()
    os.makedirs(args.save_path, exist_ok=True)
    
    num_gpus = torch.cuda.device_count()
    print(f"=== ImageNet NCL Multi-GPU Training ===")
    print(f"Detected GPUs: {num_gpus} (Allocating 1 model per GPU)")
    print(f"Batch Size: {args.batch_size} | Epochs: {args.epochs}")

    # 1. 모델별 GPU 할당 계획
    devices = [torch.device(f'cuda:{i % num_gpus}') for i in range(4)]
    
    model_configs = [
        ('ResNet-18', 'resnet18.a1_in1k'),
        ('Inception-v3', 'inception_v3.tv_in1k'),
        ('ViT-Tiny', 'vit_tiny_patch16_224.augreg_in21k'),
        ('DeiT-Tiny', 'deit_tiny_patch16_224.fb_in1k')
    ]

    models = []
    optimizers = []

    print("Loading Models to dedicated GPUs...")
    for idx, (name, tag) in enumerate(model_configs):
        device = devices[idx]
        print(f"  - {name} -> {device}")
        
        net = timm.create_model(tag, pretrained=True, num_classes=1000)
        net = NormalizationWrapper(net).to(device)
        net.train()
        
        models.append(net)
        optimizers.append(optim.AdamW(net.parameters(), lr=args.lr))

    # 2. 데이터셋 (Train)
    train_dir = os.path.join(args.data_path, 'train')
    if not os.path.exists(train_dir): train_dir = args.data_path

    transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])

    # Worker 수 조절 (에러 방지용으로 약간 줄임)
    dataset = datasets.ImageFolder(root=train_dir, transform=transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)

    criterion = nn.CrossEntropyLoss()

    # 3. 학습 루프
    for epoch in range(args.epochs):
        total_ce_loss = 0
        total_ncl_loss = 0
        
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for imgs, lbls in pbar:
            grads = []
            loss_ce_sum = 0
            
            # ★ 핵심 수정: Flash Attention 비활성화 (2차 미분 지원 위해 Math 모드 강제) ★
            # enable_flash=False, enable_mem_efficient=False -> 표준 연산 사용
            with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True):
                
                # [Step 1] 각 GPU별로 Forward & Input Gradient 계산
                for i, model in enumerate(models):
                    device = devices[i]
                    opt = optimizers[i]
                    opt.zero_grad()
                    
                    imgs_dev = imgs.to(device)
                    lbls_dev = lbls.to(device)
                    imgs_dev.requires_grad = True 
                    
                    logits = model(imgs_dev)
                    loss = criterion(logits, lbls_dev)
                    
                    # Double Backward를 위한 create_graph=True
                    input_grad = torch.autograd.grad(loss, imgs_dev, create_graph=True)[0]
                    
                    grads.append(input_grad.view(imgs_dev.size(0), -1).to(devices[0]))
                    loss_ce_sum = loss_ce_sum + loss.to(devices[0])

                # [Step 2] NCL Loss 계산 (GPU 0번에서 수행)
                loss_ncl = torch.tensor(0.0, device=devices[0])
                for i in range(len(models)):
                    for j in range(i + 1, len(models)):
                        cos_sim = F.cosine_similarity(grads[i], grads[j], dim=1)
                        loss_ncl = loss_ncl + F.relu(cos_sim).mean()

                # [Step 3] 최종 Backward & Update
                total_loss = loss_ce_sum + (LAMBDA_NCL * loss_ncl)
                total_loss.backward()
                
                for opt in optimizers:
                    opt.step()

                total_ce_loss += loss_ce_sum.item()
                total_ncl_loss += loss_ncl.item()
                pbar.set_postfix(CE=f"{loss_ce_sum.item()/4:.2f}", NCL=f"{loss_ncl.item():.4f}")

        # 저장
        print(f"\nSaving Epoch {epoch+1}...")
        save_keys = ['ResNet-18', 'Inception-v3', 'ViT-Tiny', 'DeiT-Tiny']
        for i, (model, key) in enumerate(zip(models, save_keys)):
            torch.save(model.model.state_dict(), os.path.join(args.save_path, f"{key}_ncl.pth"))

    print("\n=== Multi-GPU Training Complete! ===")

if __name__ == "__main__":
    main()