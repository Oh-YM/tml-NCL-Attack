import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
import os
import pandas as pd
import numpy as np
from tqdm import tqdm

# --- 1. 설정 ---
BATCH_SIZE = 64
DATA_DIR = "./data/imagenet/val" # 이미지넷 검증 데이터셋 경로
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
OUTPUT_FILE = "Clean_Accuracy_Comparison_Final.csv"

# 평가할 모델 리스트
# 중요: ViT-Tiny는 Standard 평가를 위해 _ft_in1k 버전을 사용
MODEL_CONFIGS = [
    ('ResNet-18', 'resnet18.a1_in1k'), 
    ('Inception-v3', 'inception_v3.tv_in1k'),
    ('ViT-Tiny', 'vit_tiny_patch16_224.augreg_in21k_ft_in1k'), 
    ('DeiT-Tiny', 'deit_tiny_patch16_224.fb_in1k')
]

# 평가할 실험 설정 (Standard + NCL 방법론들)
EXPERIMENTS = {
    "Standard": {"type": "standard", "path": None},
    "Hybrid (Margin+Shield)": {"type": "tuning", "path": "checkpoints/hybrid_final/Hybrid_B_L0.5_S1.0"},
    "Margin Only": {"type": "tuning", "path": "checkpoints/tuning/margin_L0.5_T0.2"},
    "Soft Shield Only": {"type": "tuning", "path": "checkpoints/tuning/soft_shield_L0.5_S1.0"},
    "Gaussian NCL": {"type": "tuning", "path": "checkpoints/hybrid/gaussian_L0.5_K20.0"}
}

# --- 2. Normalization Wrappers ---

# A. 일반적인 ImageNet Normalization (ResNet, Inception, DeiT, 그리고 NCL 학습 모델용)
class StandardNormalization(nn.Module):
    def __init__(self, model):
        super(StandardNormalization, self).__init__()
        self.model = model
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)

# B. AugReg ViT 전용 Normalization (Standard ViT-Tiny 평가용)
class ViTAugRegNormalization(nn.Module):
    def __init__(self, model):
        super(ViTAugRegNormalization, self).__init__()
        self.model = model
        # AugReg 모델은 0.5/0.5를 사용해야 제 성능이 나옴
        self.register_buffer('mean', torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)

def get_dataloader():
    """main.py와 동일한 Class-Balanced Sampling (1000장)"""
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor()
    ])
    
    val_dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
    
    # Class-Balanced Sampling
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
    """
    실험 타입과 모델 종류에 따라 올바른 가중치와 Normalization을 적용하여 로드
    """
    if exp_config["type"] == "standard":
        # === [Standard Model Loading] ===
        net = timm.create_model(timm_name, pretrained=True, num_classes=1000)
        
        # ViT-Tiny (Standard)인 경우에만 0.5 Normalization 적용
        if "ViT-Tiny" in model_key:
            net = ViTAugRegNormalization(net).to(DEVICE)
        else:
            net = StandardNormalization(net).to(DEVICE)
            
    else:
        # === [NCL / Tuning Model Loading] ===
        # 중요: NCL 모델은 학습할 때 'vit_tiny_patch16_224.augreg_in21k' 구조를 사용했음.
        # 따라서 체크포인트 로드를 위해 구조 이름을 원래대로 맞춤.
        load_timm_name = timm_name
        if "ViT-Tiny" in model_key:
            load_timm_name = 'vit_tiny_patch16_224.augreg_in21k'
            
        net = timm.create_model(load_timm_name, pretrained=False, num_classes=1000)
        
        # 체크포인트 로드
        ckpt_path = os.path.join(exp_config["path"], f"{model_key}_ncl.pth")
        if os.path.exists(ckpt_path):
            net.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
        else:
            print(f"  [Warning] Checkpoint not found: {ckpt_path}")
            return None
            
        # NCL 훈련 코드는 일반 StandardNormalization(0.485...)을 사용했으므로 이를 적용
        net = StandardNormalization(net).to(DEVICE)
        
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

# --- 3. Main Execution ---
def main():
    print(">>> Loading Data (1000 samples)...")
    loader = get_dataloader()
    
    results = []
    print("\n>>> Starting Clean Accuracy Evaluation...")
    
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
                # print(f"  - {key}: {acc:.2f}%")
                
            except Exception as e:
                print(f"  [Error] {key}: {e}")
                row[key] = "Error"
        
        if accuracies:
            avg_acc = np.mean(accuracies)
            row["Average"] = f"{avg_acc:.2f}%"
        else:
            row["Average"] = "-"
            
        results.append(row)

    # DataFrame 생성 및 저장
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