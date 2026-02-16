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

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu_id', type=str, default='0')
    parser.add_argument('--victim', type=str, required=True)
    parser.add_argument('--attack_method', type=str, required=True) 
    parser.add_argument('--fusion_strategy', type=str, default='SimpleAvg') 
    
    # [범용성 확보] 어떤 이름이 들어와도 처리 가능하도록 수정
    parser.add_argument('--model_type', type=str, required=True, 
                        help='standard, hybrid, margin, soft_shield, gaussian, etc.')
    
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--max_samples', type=int, default=1000)
    parser.add_argument('--save_dir', type=str, default='logs/final_results')
    parser.add_argument('--data_dir', type=str, default="./data/imagenet/val")
    parser.add_argument('--checkpoint_dir', type=str, default=None, 
                        help='Path to checkpoint folder (Required unless model_type is standard)')
    return parser.parse_args()

def load_source_models(model_type, checkpoint_dir=None):
    print(f">>> Loading Source Models (Type: {model_type})...")
    models = []
    
    # [설정] ViT-Tiny는 반드시 1k Fine-tuned 버전을 사용해야 함
    configs = [
        ('ResNet-18', 'resnet18.a1_in1k'), 
        ('Inception-v3', 'inception_v3.tv_in1k'),
        ('ViT-Tiny', 'vit_tiny_patch16_224.augreg_in21k_ft_in1k'), 
        ('DeiT-Tiny', 'deit_tiny_patch16_224.fb_in1k')
    ]
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # [Standard 모드 체크]
    is_standard = (model_type.lower() == 'standard')
    
    if not is_standard and checkpoint_dir is None:
        raise ValueError(f"❌ For model_type='{model_type}', --checkpoint_dir MUST be provided!")

    for key, timm_name in configs:
        # 1. 모델 생성 (Standard면 Pretrained=True, 아니면 False)
        net = timm.create_model(timm_name, pretrained=is_standard, num_classes=1000)
        
        # 2. Normalization Wrapper 적용 (ViT-Tiny 분기 필수)
        if 'ViT-Tiny' in key:
            net = ViTNormalizationWrapper(net)
            print(f"    - {key}: Applied ViT Norm (0.5)")
        else:
            net = NormalizationWrapper(net)
            print(f"    - {key}: Applied Standard Norm")

        # 3. 가중치 로드 (Standard가 아닐 경우에만)
        if not is_standard:
            target_file = None
            # 폴더 내에서 "{key}"로 시작하고 ".pth"로 끝나는 파일 검색
            # 예: "ResNet-18_hybrid_ncl.pth", "ResNet-18_new_method.pth" 모두 가능
            if os.path.exists(checkpoint_dir):
                for f in os.listdir(checkpoint_dir):
                    if f.startswith(key) and f.endswith(".pth"):
                        target_file = os.path.join(checkpoint_dir, f)
                        break
            
            if target_file:
                # Wrapper로 감싸져 있으므로 net.model에 로드
                net.model.load_state_dict(torch.load(target_file, map_location='cpu'))
                print(f"    ✅ Loaded Weights: {os.path.basename(target_file)}")
            else:
                raise FileNotFoundError(f"❌ Checkpoint not found for {key} in {checkpoint_dir}")
        else:
            print(f"    ✅ Loaded Pretrained: {key}")
            
        net.to(device).eval()
        models.append(net)
        
    return models

def main():
    seed_everything(42)
    args = get_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    
    # [핵심] model_type과 checkpoint_dir를 모두 전달하여 유연하게 로드
    source_models = load_source_models(args.model_type, args.checkpoint_dir)
    
    # Victim Load
    victim_map = {
        'ViT-B': 'vit_base_patch16_224', 'PiT-B': 'pit_b_224', 'CaiT-S': 'cait_s24_224',
        'ViS': 'visformer_small', 'DeiT-B': 'deit_base_patch16_224', 'TNT-S': 'tnt_s_patch16_224',
        'LeViT': 'levit_256', 'ConV': 'convit_base', 'Swin-B': 'swin_base_patch4_window7_224',
        'RN50': 'resnet50', 'RN152': 'resnet152', 'DN201': 'densenet201', 'DN169': 'densenet169',
        'VGG16': 'vgg16', 'VGG19': 'vgg19', 'WRN101': 'wide_resnet101_2', 'BiT50': 'resnetv2_50x1_bit'
    }
    timm_name = victim_map.get(args.victim, args.victim)
    victim_model = timm.create_model(timm_name, pretrained=True)
    victim_model = NormalizationWrapper(victim_model).to(DEVICE).eval()

    print(f">>> Victim: {args.victim} | Attack: {args.fusion_strategy} + {args.attack_method}")

    # Attack Setup
    if 'DI' in args.attack_method: di_prob = 0.5
    else: di_prob = 0.0
    if 'I-FGSM' in args.attack_method and 'MI' not in args.attack_method: decay = 0.0
    else: decay = 1.0 # decay(mu) = 1.0 from paper

    # [수정됨] Fair Comparison (Total Steps = 160)
    # 기존 STEPS(10)를 160으로 하드코딩 교체, ALPHA는 0.8/255 사용
    kwargs = {'eps': EPS, 'alpha': ALPHA, 'steps': 160, 'decay': decay, 'prob': di_prob}

    attacker = None
    if args.fusion_strategy in ['SMER', 'SVRE', 'CWA', 'NAMEA']:
        if args.fusion_strategy == 'SMER': 
            attacker = SMER(source_models, **kwargs)
        elif args.fusion_strategy == 'SVRE': 
            attacker = SVRE(source_models, **kwargs)
        elif args.fusion_strategy == 'CWA': 
            attacker = MICWA(source_models, **kwargs)
        elif args.fusion_strategy == 'NAMEA': 
            # NAMEA는 steps 파라미터 대신 T와 K 파라미터를 사용 (T*K = 10*16 = 160)
            # NAMEA 클래스가 받는 인자명(T, K)을 맞춰주기 위해 kwargs에서 steps 제거하고 명시적 전달
            namea_kwargs = {k: v for k, v in kwargs.items() if k != 'steps'}
            namea_kwargs['T'] = 10
            namea_kwargs['K'] = 16
            attacker = NAMEA(source_models, **namea_kwargs)
    else: 
        if args.fusion_strategy == 'AdaEA': fusion = AdaEAFusion(beta=10.0)
        elif args.fusion_strategy == 'G-CRA': fusion = GCRA(source_models, DEVICE)
        else: fusion = SimpleAvg(source_models, DEVICE)
        fusion.models = source_models; fusion.device = DEVICE
        
        if 'DI' in args.attack_method:
             if 'MI' in args.attack_method: attacker = DMIFGSM(fusion, **kwargs)
             else: attacker = DIFGSM(fusion, **kwargs)
        else:
            if 'MI' in args.attack_method: attacker = MIFGSM(fusion, **kwargs)
            else: attacker = MIFGSM(fusion, **kwargs)

    # DataLoader
    transform = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    full_dataset = datasets.ImageFolder(args.data_dir, transform=transform)
    targets = torch.tensor(full_dataset.targets)
    class_indices = []
    for c in range(1000):
        indices = (targets == c).nonzero(as_tuple=True)[0]
        if len(indices) > 0: class_indices.append(indices[0].item())
    subset = torch.utils.data.Subset(full_dataset, class_indices)
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    total, success = 0, 0
    num_batches = min(len(loader), (args.max_samples // args.batch_size) + 1)
    
    # Adv Image 저장 경로 설정
    # Standard 모드일 경우 checkpoint_dir가 없을 수 있으므로 처리
    if args.checkpoint_dir:
        ckpt_name = args.checkpoint_dir.rstrip('/').split('/')[-1]
    else:
        ckpt_name = "Standard_Pretrained"

    adv_save_dir = os.path.join("adv_images", ckpt_name, args.fusion_strategy, args.attack_method)
    os.makedirs(adv_save_dir, exist_ok=True)
    
    pbar = tqdm(loader, total=num_batches)
    for i, (images, labels) in enumerate(pbar):
        if total >= args.max_samples: break
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        
        # 1. Check if Adv Images Exist
        first_img_path = os.path.join(adv_save_dir, f"batch_{i}_img_0.png")
        if os.path.exists(first_img_path):
            # Load Existing
            loaded_batch = []
            for j in range(images.size(0)):
                img_path = os.path.join(adv_save_dir, f"batch_{i}_img_{j}.png")
                from torchvision.io import read_image
                img = read_image(img_path).float() / 255.0
                loaded_batch.append(img)
            adv_images = torch.stack(loaded_batch).to(DEVICE)
        else:
            # Generate New
            if args.fusion_strategy in ['SMER', 'SVRE', 'CWA', 'NAMEA']:
                adv_images = attacker.run(images, labels)
            else:
                adv_images = attacker.forward(images, labels)
            
            from torchvision.utils import save_image
            for j in range(adv_images.size(0)):
                save_path = os.path.join(adv_save_dir, f"batch_{i}_img_{j}.png")
                save_image(adv_images[j], save_path) 

        # 2. Evaluation
        with torch.no_grad():
            preds = victim_model(adv_images).argmax(dim=1)
            success += (preds != labels).sum().item()
            total += labels.size(0)
        pbar.set_description(f"ASR: {100*success/total:.2f}%")

    # Save Result
    save_base = args.save_dir
    os.makedirs(os.path.join(save_base, ckpt_name), exist_ok=True)
    
    res = {
        'victim': args.victim, 'attack': args.attack_method, 'fusion': args.fusion_strategy, 
        'model_type': args.model_type, 'checkpoint': ckpt_name, 'asr': 100*success/total
    }
    filename = f"{args.victim}_{args.fusion_strategy}_{args.attack_method}.json"
    with open(os.path.join(save_base, ckpt_name, filename), 'w') as f:
        json.dump(res, f, indent=4)

if __name__ == "__main__":
    main()