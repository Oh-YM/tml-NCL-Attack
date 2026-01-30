import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
import os
from tqdm import tqdm

# --- 설정 ---
BATCH_SIZE = 128
DATA_DIR = './data/imagenet/val'         # ImageNet Validation 데이터셋 경로
MODEL_DIR = './checkpoints/imagenet/ncl' # 학습된 모델이 저장된 경로
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def load_models():
    models = []
    # 학습 코드에서 저장한 파일명과 일치해야 합니다.
    configs = [
        ('ResNet-18', 'resnet18.a1_in1k', 'ResNet-18_ncl.pth'),
        ('Inception-v3', 'inception_v3.tv_in1k', 'Inception-v3_ncl.pth'),
        ('ViT-Tiny', 'vit_tiny_patch16_224.augreg_in21k', 'ViT-Tiny_ncl.pth'),
        ('DeiT-Tiny', 'deit_tiny_patch16_224.fb_in1k', 'DeiT-Tiny_ncl.pth')
    ]

    print(f">>> Loading NCL Fine-tuned Models from {MODEL_DIR}...")
    loaded_models = []
    for name, timm_name, ckpt_name in configs:
        ckpt_path = os.path.join(MODEL_DIR, ckpt_name)
        
        # 모델 구조 생성
        try:
            model = timm.create_model(timm_name, pretrained=False, num_classes=1000)
            
            # 가중치 로드
            if os.path.exists(ckpt_path):
                state_dict = torch.load(ckpt_path, map_location=DEVICE)
                model.load_state_dict(state_dict)
                print(f"    ✅ Loaded {name}")
            else:
                print(f"    ❌ Warning: {ckpt_name} not found! Skipping...")
                continue
                
            model.to(DEVICE)
            model.eval()
            loaded_models.append((name, model))
        except Exception as e:
            print(f"    ❌ Error loading {name}: {e}")
            
    return loaded_models

def evaluate():
    # ImageNet Val 전처리 (Standard Transform)
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 데이터셋 로드
    if not os.path.exists(DATA_DIR):
        print(f"Error: Data directory '{DATA_DIR}' does not exist.")
        return

    val_dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    
    models = load_models()
    if not models:
        print("No models loaded.")
        return

    print(f"\n>>> Starting Clean Accuracy Evaluation on {len(val_dataset)} images...")
    
    results = {}
    avg_acc_sum = 0
    
    for name, model in models:
        correct = 0
        total = 0
        
        # 모델 하나씩 순차적으로 평가
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"Evaluating {name}"):
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        acc = 100 * correct / total
        results[name] = acc
        avg_acc_sum += acc
        print(f"    -> {name} Accuracy: {acc:.2f}%")
        
    print("\n" + "="*30)
    print("   📊 Final Clean Accuracy")
    print("="*30)
    for name, acc in results.items():
        print(f"   • {name:<15}: {acc:.2f}%")
    print("-" * 30)
    print(f"   • {'Average':<15}: {avg_acc_sum/len(models):.2f}%")
    print("="*30)

if __name__ == '__main__':
    evaluate()