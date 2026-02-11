import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
import os
import pandas as pd
from tqdm import tqdm
import numpy as np

# --- 1. 설정 ---
BATCH_SIZE = 64
DATA_DIR = "./data/imagenet/val"
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
OUTPUT_FILE = "Clean_Accuracy_Comparison_Fixed.csv"

# [수정됨] ViT-Tiny 모델명을 ImageNet-1k Finetuned 버전으로 변경
MODEL_CONFIGS = [
    ('ResNet-18', 'resnet18.a1_in1k'), 
    ('Inception-v3', 'inception_v3.tv_in1k'),
    ('ViT-Tiny', 'vit_tiny_patch16_224.augreg_in21k_ft_in1k'), # <-- 여기 수정됨
    ('DeiT-Tiny', 'deit_tiny_patch16_224.fb_in1k')
]

# 평가할 체크포인트 설정
EXPERIMENTS = {
    "Standard": {"type": "standard", "path": None},
    "Hybrid (Margin+Shield)": {"type": "tuning", "path": "checkpoints/hybrid_final/Hybrid_B_L0.5_S1.0"},
    "Margin Only": {"type": "tuning", "path": "checkpoints/tuning/margin_L0.5_T0.2"},
    "Soft Shield Only": {"type": "tuning", "path": "checkpoints/tuning/soft_shield_L0.5_S1.0"},
    "Gaussian NCL": {"type": "tuning", "path": "checkpoints/hybrid/gaussian_L0.5_K20.0"}
}

# --- 2. Helper Classes & Functions ---
class NormalizationWrapper(nn.Module):
    def __init__(self, model):
        super(NormalizationWrapper, self).__init__()
        self.model = model
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(self, x):
        return self.model((x - self.mean) / self.std)

def get_dataloader():
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor()
    ])
    
    val_dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
    
    # Class-Balanced Sampling (1000 images)
    targets = torch.tensor(val_dataset.targets)
    class_indices = []
    for c in range(1000):
        indices = (targets == c).nonzero(as_tuple=True)[0]
        if len(indices) > 0:
            class_indices.append(indices[0].item())
            
    subset_dataset = torch.utils.data.Subset(val_dataset, class_indices)
    loader = DataLoader(subset_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    return loader

def load_model(timm_name, model_key, exp_config):
    # Standard 모델 로드 시에도 _ft_in1k 모델명을 사용하면 올바른 1k 가중치를 가져옴
    if exp_config["type"] == "standard":
        net = timm.create_model(timm_name, pretrained=True, num_classes=1000)
    else:
        # NCL 모델 로드 (구조는 동일하므로 체크포인트 로드 문제 없음)
        net = timm.create_model(timm_name, pretrained=False, num_classes=1000)
        ckpt_path = os.path.join(exp_config["path"], f"{model_key}_ncl.pth")
        
        if os.path.exists(ckpt_path):
            net.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
        else:
            print(f"  [Warning] Checkpoint not found: {ckpt_path}")
            return None
            
    net = NormalizationWrapper(net).to(DEVICE)
    net.eval()
    return net

def evaluate(model, loader):
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100 * correct / total

def main():
    loader = get_dataloader()
    results = []

    print("\n>>> Starting Clean Accuracy Evaluation (Fixed ViT)...")
    
    for exp_name, config in EXPERIMENTS.items():
        print(f"\nEvaluating: {exp_name}")
        row = {"Method": exp_name}
        accuracies = []
        
        for key, timm_name in MODEL_CONFIGS:
            try:
                model = load_model(timm_name, key, config)
                if model is None:
                    acc = None
                else:
                    acc = evaluate(model, loader)
                    accuracies.append(acc)
                
                row[key] = f"{acc:.2f}%" if acc is not None else "-"
            except Exception as e:
                print(f"  [Error] {key}: {e}")
                row[key] = "Error"
        
        if accuracies:
            avg_acc = np.mean(accuracies)
            row["Average"] = f"{avg_acc:.2f}%"
        else:
            row["Average"] = "-"
            
        results.append(row)

    df = pd.DataFrame(results)
    cols = ["Method", "ResNet-18", "Inception-v3", "ViT-Tiny", "DeiT-Tiny", "Average"]
    df = df[cols]
    
    print("\n>>> Evaluation Results:")
    try:
        import tabulate
        print(df.to_markdown(index=False))
    except ImportError:
        print(df)
        
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\n✅ Results saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()