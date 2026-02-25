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
    parser.add_argument('--model_type', type=str, required=True, 
                        help='standard, hybrid, margin, soft_shield, gaussian, etc.')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--max_samples', type=int, default=1000)
    parser.add_argument('--save_dir', type=str, default='logs/final_results_10step')
    parser.add_argument('--data_dir', type=str, default="./data/imagenet/val")
    parser.add_argument('--checkpoint_dir', type=str, default=None, 
                        help='Path to checkpoint folder (Required unless model_type is standard)')
    return parser.parse_args()

def load_source_models(model_type, checkpoint_dir=None):
    print(f">>> Loading Source Models (Type: {model_type})...")
    models = []
    
    # 순정(Vanilla) 모델 가중치 사용
    configs = [
        ('ResNet-18', 'resnet18'),         
        ('Inception-v3', 'inception_v3'),  
        ('ViT-Tiny', 'vit_tiny_patch16_224'), 
        ('DeiT-Tiny', 'deit_tiny_patch16_224') 
    ]
    
    # configs = [
    #     ('ResNet-18_1', 'resnet18'),
    #     ('ResNet-18_2', 'resnet18'),
    #     ('ResNet-18_3', 'resnet18'),
    #     ('ResNet-18_4', 'resnet18')
    # ]
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    is_standard = (model_type.lower() == 'standard')
    
    if not is_standard and checkpoint_dir is None:
        raise ValueError(f"❌ For model_type='{model_type}', --checkpoint_dir MUST be provided!")

    for key, timm_name in configs:
        net = timm.create_model(timm_name, pretrained=is_standard, num_classes=1000)
        
        if 'ViT-Tiny' in key:
            net = ViTNormalizationWrapper(net)
            print(f"    - {key}: Applied ViT Norm (0.5)")
        else:
            net = NormalizationWrapper(net)
            print(f"    - {key}: Applied Standard Norm")

        if not is_standard:
            target_file = None
            if os.path.exists(checkpoint_dir):
                for f in os.listdir(checkpoint_dir):
                    if f.startswith(key) and f.endswith(".pth"):
                        target_file = os.path.join(checkpoint_dir, f)
                        break
            
            if target_file:
                # 1. 먼저 체크포인트를 메모리에 올립니다.
                checkpoint = torch.load(target_file, map_location='cpu')
                
                # 2. [마법의 호환성 코드] 딕셔너리인지 확인하고 알맞게 까서 넣습니다.
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    net.model.load_state_dict(checkpoint['model_state_dict']) # Margin (신버전)
                else:
                    net.model.load_state_dict(checkpoint) # ERM (구버전)
                    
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
    
    source_models = load_source_models(args.model_type, args.checkpoint_dir)
    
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

    # [수정됨] 전체 Steps = 10으로 통일 (빠른 실험용)
    if 'DI' in args.attack_method: di_prob = 0.5
    else: di_prob = 0.0
    if 'I-FGSM' in args.attack_method and 'MI' not in args.attack_method: decay = 0.0
    else: decay = 1.0 

    kwargs = {'eps': EPS, 'alpha': ALPHA, 'steps': 10, 'decay': decay, 'prob': di_prob}

    attacker = None
    if args.fusion_strategy in ['SMER', 'SVRE', 'CWA', 'NAMEA']:
        if args.fusion_strategy == 'SMER': 
            attacker = SMER(source_models, **kwargs)
        elif args.fusion_strategy == 'SVRE': 
            attacker = SVRE(source_models, **kwargs)
        elif args.fusion_strategy == 'CWA': 
            attacker = MICWA(source_models, **kwargs)
        elif args.fusion_strategy == 'NAMEA': 
            attacker = NAMEA(source_models, **kwargs)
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
    
    if args.checkpoint_dir:
        parts = args.checkpoint_dir.rstrip('/').split('/')
        ckpt_name = f"{parts[-2]}_{parts[-1]}"
    else:
        ckpt_name = "Standard_Pretrained"

    adv_save_dir = os.path.join("adv_images", ckpt_name, args.fusion_strategy, args.attack_method)
    os.makedirs(adv_save_dir, exist_ok=True)
    
    pbar = tqdm(loader, total=num_batches)
    for i, (images, labels) in enumerate(pbar):
        if total >= args.max_samples: break
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        
        first_img_path = os.path.join(adv_save_dir, f"batch_{i}_img_0.png")
        if os.path.exists(first_img_path):
            loaded_batch = []
            for j in range(images.size(0)):
                img_path = os.path.join(adv_save_dir, f"batch_{i}_img_{j}.png")
                from torchvision.io import read_image
                img = read_image(img_path).float() / 255.0
                loaded_batch.append(img)
            adv_images = torch.stack(loaded_batch).to(DEVICE)
        else:
            if args.fusion_strategy in ['SMER', 'SVRE', 'CWA', 'NAMEA']:
                adv_images = attacker.run(images, labels)
            else:
                adv_images = attacker.forward(images, labels)
            
            from torchvision.utils import save_image
            for j in range(adv_images.size(0)):
                save_path = os.path.join(adv_save_dir, f"batch_{i}_img_{j}.png")
                save_image(adv_images[j], save_path) 

        with torch.no_grad():
            preds = victim_model(adv_images).argmax(dim=1)
            success += (preds != labels).sum().item()
            total += labels.size(0)
        pbar.set_description(f"ASR: {100*success/total:.2f}%")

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