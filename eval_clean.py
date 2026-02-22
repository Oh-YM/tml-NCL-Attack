import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
import os
import argparse
from tqdm import tqdm

# --- Normalization Wrappers (기존과 동일) ---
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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint_dir', type=str, required=True, help='Path to epoch folder')
    parser.add_argument('--data_dir', type=str, default="./data/imagenet/val")
    parser.add_argument('--batch_size', type=int, default=128)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    configs = [
        ('ResNet-18', 'resnet18'), ('Inception-v3', 'inception_v3'),
        ('ViT-Tiny', 'vit_tiny_patch16_224'), ('DeiT-Tiny', 'deit_tiny_patch16_224')
    ]
    
    models = []
    print(f"\n>>> Loading Models from: {args.checkpoint_dir}")
    for key, timm_name in configs:
        net = timm.create_model(timm_name, pretrained=False, num_classes=1000)
        net = ViTNormalizationWrapper(net) if 'ViT-Tiny' in key else NormalizationWrapper(net)
        
        # 가중치 파일 찾기
        target_file = next((f for f in os.listdir(args.checkpoint_dir) if f.startswith(key) and f.endswith(".pth")), None)
        if target_file:
            net.model.load_state_dict(torch.load(os.path.join(args.checkpoint_dir, target_file), map_location='cpu'))
            print(f"  ✅ Loaded: {key}")
        else:
            print(f"  ❌ Not Found: {key}")
            return
            
        net.to(device).eval()
        models.append((key, net))

    # 데이터 로더 (중앙 크롭만 사용)
    transform = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()
    ])
    val_dataset = datasets.ImageFolder(args.data_dir, transform=transform)
    # 빠른 테스트를 위해 5,000장만 샘플링 (ImageNet Val은 원래 5만 장)
    subset_indices = torch.randperm(len(val_dataset))[:5000] 
    subset = torch.utils.data.Subset(val_dataset, subset_indices)
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    corrects = {key: 0 for key, _ in models}
    ensemble_correct = 0
    total = 0

    print("\n>>> Evaluating Clean Accuracy (5,000 images)...")
    with torch.no_grad():
        for images, labels in tqdm(loader):
            images, labels = images.to(device), labels.to(device)
            ensemble_logits = 0
            
            for key, model in models:
                logits = model(images)
                ensemble_logits += logits
                preds = logits.argmax(dim=1)
                corrects[key] += (preds == labels).sum().item()
                
            ensemble_preds = ensemble_logits.argmax(dim=1)
            ensemble_correct += (ensemble_preds == labels).sum().item()
            total += labels.size(0)

    print("\n" + "="*40)
    print(f"📊 Clean Accuracy Results ({args.checkpoint_dir.split('/')[-1]})")
    print("="*40)
    for key, _ in models:
        print(f" - {key:<15}: {100 * corrects[key] / total:.2f}%")
    print("-" * 40)
    print(f" 🏆 Ensemble Avg : {100 * ensemble_correct / total:.2f}%")
    print("="*40 + "\n")

if __name__ == "__main__":
    main()