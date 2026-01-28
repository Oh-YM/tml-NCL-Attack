import torch
import os
import matplotlib.pyplot as plt
from torchvision import transforms
from utils.data import load_data
from models.loader import load_victim
import argparse

# --- 설정 ---
parser = argparse.ArgumentParser()
parser.add_argument('--dataset_path', default='./data/imagenet')
parser.add_argument('--batch_size', type=int, default=5)
parser.add_argument('--victim', type=str, default='ResNet-50')
parser.add_argument('--max_samples', type=int, default=5)
parser.add_argument('--seed', type=int, default=42)
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. 데이터 로드 (현재 상태: -2 ~ 2 정규화 추정)
print(">>> 데이터 로드 중...")
loader = load_data(args)
images, labels = next(iter(loader))
images, labels = images.to(device), labels.to(device)

# 2. 이미지 복원 (시각화용: -2~2 -> 0~1)
# ImageNet 표준 Mean/Std 역연산
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
unnorm_images = images * std + mean
unnorm_images = torch.clamp(unnorm_images, 0, 1)

# 3. 이미지 저장 (눈으로 확인!)
print(f">>> 첫 번째 이미지를 'check_image.png'로 저장합니다.")
to_pil = transforms.ToPILImage()
to_pil(unnorm_images[0].cpu()).save("check_image.png")
print("    (이 파일을 열어서 정상적인 사진인지 확인하세요!)")

# 4. 모델 로드
print(">>> 모델 로드 중...")
model = load_victim(args.victim, device)
model.eval()

# 5. 테스트 A: 정규화된 입력 (-2 ~ 2) 그대로 넣기
print("\n[Test A] 정규화된 입력 (-2 ~ 2) 사용")
with torch.no_grad():
    preds_a = model(images).argmax(1)
    acc_a = (preds_a == labels).float().mean()
    print(f"  - 정확도: {acc_a.item()*100:.1f}%")
    print(f"  - 예측: {preds_a.tolist()}")
    print(f"  - 정답: {labels.tolist()}")

# 6. 테스트 B: 역정규화된 입력 (0 ~ 1) 넣기 (혹시 모델이 이걸 원하나?)
print("\n[Test B] 0 ~ 1 범위 입력 사용 (Un-normalized)")
with torch.no_grad():
    preds_b = model(unnorm_images).argmax(1)
    acc_b = (preds_b == labels).float().mean()
    print(f"  - 정확도: {acc_b.item()*100:.1f}%")
    print(f"  - 예측: {preds_b.tolist()}")

# 7. 라벨 매핑 확인 (폴더 이름 확인)
try:
    dataset = loader.dataset
    if hasattr(dataset, 'dataset'): dataset = dataset.dataset # Subset인 경우
    print(f"\n[Info] 라벨 0번에 해당하는 폴더: {dataset.classes[0]}")
    print("       (정상이라면 'n01440764' 여야 합니다)")
except:
    print("\n[Info] 폴더 정보를 확인할 수 없습니다.")

print("\n>>> 진단 종료.")