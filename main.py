import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
import os
import argparse
import json
from tqdm import tqdm
from utils.helper import seed_everything

# Import Attacks
from attacks.fgsm import FGSM
from attacks.mifgsm import MIFGSM
from attacks.difgsm import DIFGSM
from attacks.dmifgsm import DMIFGSM
from attacks.svre import SVRE
from attacks.smer import SMER
from attacks.mi_cwa import MICWA
from attacks.namea import NAMEA 

# Import Fusions
from fusion.simple_avg import SimpleAvg
from fusion.adaea import AdaEAFusion
from fusion.gcra import GCRA

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
EPS = 8/255
ALPHA = 0.8/255
STEPS = 10

# --- Normalization Wrapper ---
class NormalizationWrapper(nn.Module):
    def __init__(self, model):
        super(NormalizationWrapper, self).__init__()
        self.model = model
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        # [0, 1] 입력 -> Normalize -> Model Forward
        return self.model((x - self.mean) / self.std)

class ViTNormalizationWrapper(nn.Module):
    def __init__(self, model):
        super(ViTNormalizationWrapper, self).__init__()
        self.model = model
        # AugReg ViT 전용 Normalization (Mean=0.5, Std=0.5)
        self.register_buffer('mean', torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu_id', type=str, default='0')
    parser.add_argument('--victim', type=str, required=True)
    parser.add_argument('--attack_method', type=str, required=True) # e.g. DI-MI-FGSM
    parser.add_argument('--fusion_strategy', type=str, default='SimpleAvg') # e.g. SMER, G-CRA, NAMEA
    parser.add_argument('--model_type', type=str, default='ncl', choices=['ncl', 'standard', 'ncl_soft_sign', 'ncl_shield', 'ncl_capacity', 'tuning'])
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--max_samples', type=int, default=1000)
    parser.add_argument('--save_dir', type=str, default='logs/ncl_results')
    parser.add_argument('--data_dir', type=str, default="./data/imagenet/val")
    parser.add_argument('--checkpoint_dir', type=str, default=None, help='Path to custom checkpoint folder')
    return parser.parse_args()

def load_source_models(model_type, checkpoint_dir=None):
    print(f">>> Loading Source Models ({model_type})...")
    models = []
    
    configs = [
        ('ResNet-18', 'resnet18.a1_in1k'), 
        ('Inception-v3', 'inception_v3.tv_in1k'),
        ('ViT-Tiny', 'vit_tiny_patch16_224.augreg_in21k'), 
        ('DeiT-Tiny', 'deit_tiny_patch16_224.fb_in1k')
    ]
    
    # 1. 모델 타입에 따른 기본 경로 및 설정
    if model_type == 'tuning':
        if checkpoint_dir is None:
            raise ValueError("For 'tuning' model_type, --checkpoint_dir must be provided.")
        base_path = checkpoint_dir
        pretrained = False
    elif model_type == 'ncl':
        base_path = "checkpoints/imagenet/ncl"
        pretrained = False
    elif model_type == 'ncl_soft_sign':
        base_path = "checkpoints/imagenet/ncl_soft_sign"
        pretrained = False
    elif model_type == 'ncl_shield':
        base_path = "checkpoints/imagenet/ncl_shield_only"
        pretrained = False
    elif model_type == 'ncl_capacity':
        base_path = "checkpoints/imagenet/ncl_capacity_only"
        pretrained = False
    else: # standard
        base_path = ""
        pretrained = True

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for key, timm_name in configs:
        # [CASE 1] NCL / Tuning Mode (Checkpoint Load)
        if not pretrained:
            pth_path = os.path.join(base_path, f"{key}_ncl.pth")
            
            # (1) 뼈대 생성
            net = timm.create_model(timm_name, pretrained=False, num_classes=1000)
            net = NormalizationWrapper(net)
            
            # (2) 가중치 로드
            if os.path.exists(pth_path):
                # Wrapper.model에 로드
                net.model.load_state_dict(torch.load(pth_path, map_location='cpu'))
                print(f"    ✅ Loaded {model_type.upper()}: {key}")
            else:
                raise FileNotFoundError(f"❌ Checkpoint not found: {pth_path}")
                
            net.to(device).eval()

        # [CASE 2] Standard Mode (Pretrained Load)
        else:
            # === [핵심 수정] ViT-Tiny Standard일 때만 모델/Norm 교체 ===
            if key == 'ViT-Tiny':
                real_name = 'vit_tiny_patch16_224.augreg_in21k_ft_in1k'
                net = timm.create_model(real_name, pretrained=True, num_classes=1000)
                
                # ViT 전용 Normalization (0.5, 0.5, 0.5)
                # (상단에 ViTNormalizationWrapper 클래스가 정의되어 있어야 합니다)
                net = ViTNormalizationWrapper(net).to(device).eval()
                print(f"    ✅ Loaded Standard (Fixed): {key} ({real_name})")
            
            else:
                # 나머지 모델 (기존 로직 유지)
                net = timm.create_model(timm_name, pretrained=True, num_classes=1000)
                # 일반 Normalization (0.485...)
                net = NormalizationWrapper(net).to(device).eval()
                print(f"    ✅ Loaded Standard: {key}")

        models.append(net)
        
    return models

def main():
    seed_everything(42) # 시드 고정 필수
    args = get_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    
    source_models = load_source_models(args.model_type, args.checkpoint_dir)
    
    # Victim Load
    victim_map = {
        # --- 4.1 ViTs & Hybrids ---
        'ViT-B': 'vit_base_patch16_224',
        'PiT-B': 'pit_b_224',
        'CaiT-S': 'cait_s24_224',
        'ViS': 'visformer_small',
        'DeiT-B': 'deit_base_patch16_224',
        'TNT-S': 'tnt_s_patch16_224',
        'LeViT': 'levit_256',
        'ConV': 'convit_base',
        'Swin-B': 'swin_base_patch4_window7_224',

        # --- 4.2 CNNs ---
        'RN50': 'resnet50',
        'RN152': 'resnet152',
        'DN201': 'densenet201',
        'DN169': 'densenet169',
        'VGG16': 'vgg16',
        'VGG19': 'vgg19',
        'WRN101': 'wide_resnet101_2',
        'BiT50': 'resnetv2_50x1_bit'
    }
    # Victim은 항상 Pretrained Standard 모델 사용
    victim_name = victim_map.get(args.victim, args.victim)
    victim_model = timm.create_model(victim_name, pretrained=True)
    victim_model = NormalizationWrapper(victim_model).to(DEVICE).eval()

    print(f">>> Setup: Attack={args.attack_method} + Fusion={args.fusion_strategy} ({args.model_type})")

    # --- [Logic] Attack Params parsing from 'attack_method' string ---
    # 1. DI Probability 설정
    if 'DI' in args.attack_method:
        di_prob = 0.5  # DI 공격이면 50% 확률 적용
    else:
        di_prob = 0.0  # 일반 공격이면 DI 절대 적용 안 함
        
    # 2. Decay (Momentum) 설정
    if 'I-FGSM' in args.attack_method and 'MI' not in args.attack_method: 
        decay = 0.0
    else:
        decay = 1.0
    
    # kwargs에 prob 추가
    kwargs = {'eps': EPS, 'alpha': ALPHA, 'steps': STEPS, 'decay': decay, 'prob': di_prob}

    attacker = None
    fusion = None

    # --- Strategy Setup ---
    # Standalone Attacks (Ensemble Logic Included)
    if args.fusion_strategy in ['SMER', 'SVRE', 'CWA', 'NAMEA']:
        if args.fusion_strategy == 'SMER':
            attacker = SMER(source_models, **kwargs)
        elif args.fusion_strategy == 'SVRE':
            attacker = SVRE(source_models, **kwargs)
        elif args.fusion_strategy == 'CWA':
            attacker = MICWA(source_models, **kwargs)
        elif args.fusion_strategy == 'NAMEA':
            # NAMEA는 DI 설정을 내부적으로 처리하거나 무시할 수 있으나, 
            # BaseAttack 상속이므로 kwargs 전달
            attacker = NAMEA(source_models, **kwargs)
            
    # Fusion-based Attacks (Base Attack + Fusion Module)
    else: 
        if args.fusion_strategy == 'AdaEA':
            fusion = AdaEAFusion(beta=10.0)
        elif args.fusion_strategy == 'G-CRA':
            fusion = GCRA(source_models, DEVICE)
        else:
            fusion = SimpleAvg(source_models, DEVICE)
            
        fusion.models = source_models
        fusion.device = DEVICE
        
        # Base Attack 생성
        if 'DI' in args.attack_method:
             if 'MI' in args.attack_method: 
                 attacker = DMIFGSM(fusion, **kwargs)
             else:
                 attacker = DIFGSM(fusion, **kwargs)
        else:
            if 'MI' in args.attack_method:
                attacker = MIFGSM(fusion, **kwargs)
            else:
                # I-FGSM (decay=0.0 handled by kwargs)
                # FGSM 클래스가 따로 있지만, 여기선 MIFGSM 구조 사용 (momentum=0)
                attacker = MIFGSM(fusion, **kwargs)

    # Run Loop
    # Transform: Resize -> Crop -> ToTensor (Normalize는 Wrapper가 함)
    transform = transforms.Compose([
        transforms.Resize(256), 
        transforms.CenterCrop(224), 
        transforms.ToTensor()
    ])
    
    # [수정 후: Class-Balanced Sampling (One per Class)]
    full_dataset = datasets.ImageFolder(args.data_dir, transform=transform)
    
    # 클래스별 첫 번째 이미지의 인덱스 추출
    targets = torch.tensor(full_dataset.targets)
    class_indices = []
    
    print(">>> Selecting 1 image per class (Class-Balanced)...")
    for c in range(1000): # ImageNet 1000 Classes
        # 해당 클래스(c)를 가진 이미지들의 인덱스를 찾음
        indices = (targets == c).nonzero(as_tuple=True)[0]
        if len(indices) > 0:
            # 첫 번째 이미지 선택 (실험 재현성을 위해 항상 첫 번째)
            class_indices.append(indices[0].item())
        else:
            print(f"Warning: Class {c} not found in dataset.")

    # 추출한 1000개의 인덱스로 Subset 생성
    subset_dataset = torch.utils.data.Subset(full_dataset, class_indices)
    
    # Shuffle=False로 설정하여 순서 고정
    loader = DataLoader(subset_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    # 전체 샘플 수 업데이트 (무조건 1000개)
    args.max_samples = 1000

    total, success = 0, 0
    # max_samples 제한 적용
    num_batches = min(len(loader), (args.max_samples // args.batch_size) + 1)
    
    pbar = tqdm(loader, total=num_batches, desc=f"Running {args.fusion_strategy}")
    
    for i, (images, labels) in enumerate(pbar):
        if total >= args.max_samples: break
        
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        
        # [수정 후 코드: 저장 및 로드 로직 추가]
        # 1. 저장 경로 설정 (공격 방법 + 소스 모델에 따라 폴더 구분)
        # 예: ./adv_images/Hybrid_B/NAMEA/
        ckpt_name = args.checkpoint_dir.split('/')[-1] if args.checkpoint_dir else "standard_pretrained"
        if args.checkpoint_dir:
            ckpt_name = args.checkpoint_dir.split('/')[-1]
        else:
            # Standard 모델이나 체크포인트 경로가 없을 경우
            ckpt_name = f"standard_{args.model_type}"
        adv_save_dir = os.path.join("adv_images", ckpt_name, args.attack_method, args.fusion_strategy)

        os.makedirs(adv_save_dir, exist_ok=True)
    
        # 배치 내의 각 이미지에 대해 개별 처리 (또는 배치 단위 저장)
        adv_images = images.clone() # 초기화

        # 2. 파일 존재 여부 확인 (첫 번째 이미지만 체크해서 판단)
        first_img_path = os.path.join(adv_save_dir, f"batch_{i}_img_0.png")

        if os.path.exists(first_img_path):
            # A. 이미지가 있으면 로드 (Generation Skip)
            # 로딩 로직 (PNG -> Tensor [0, 1])
            loaded_batch = []
            for j in range(images.size(0)):
                img_path = os.path.join(adv_save_dir, f"batch_{i}_img_{j}.png")
                # torchvision.io.read_image는 [0, 255] uint8 반환 -> float -> [0, 1]
                from torchvision.io import read_image
                img = read_image(img_path).float() / 255.0
                loaded_batch.append(img)
            adv_images = torch.stack(loaded_batch).to(DEVICE)
        
        else:
            # B. 이미지가 없으면 공격 수행 (Generation)
            if fusion:
                adv_images = attacker.run(images, labels)
            else:
                adv_images = attacker.forward(images, labels)
            
            # C. 결과 저장 (Tensor [0, 1] -> PNG [0, 255])
            from torchvision.utils import save_image
            for j in range(adv_images.size(0)):
                save_path = os.path.join(adv_save_dir, f"batch_{i}_img_{j}.png")
                save_image(adv_images[j], save_path) 
        
        # Evaluation
        with torch.no_grad():
            preds = victim_model(adv_images).argmax(dim=1)
            success += (preds != labels).sum().item()
            total += labels.size(0)
            
        pbar.set_description(f"ASR: {100*success/total:.2f}%")

    # Save Results
    save_base = args.save_dir
    os.makedirs(os.path.join(save_base, args.victim), exist_ok=True)
    
    res = {
        'victim': args.victim, 
        'attack': args.attack_method, 
        'fusion': args.fusion_strategy, 
        'model_type': args.model_type, 
        'asr': 100*success/total
    }
    
    filename = f"{args.attack_method}_{args.fusion_strategy}.json"
    with open(os.path.join(save_base, args.victim, filename), 'w') as f:
        json.dump(res, f, indent=4)
        
    print(f"✅ Experiment Done. ASR: {res['asr']:.2f}% (Saved to {filename})")

if __name__ == "__main__":
    main()