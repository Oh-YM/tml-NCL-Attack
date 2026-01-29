import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
import os
import argparse
import json
from tqdm import tqdm
from utils.helper import seed_everything # utils/helper.py에 있어야 함

# Import Attacks
from attacks.fgsm import FGSM
from attacks.mifgsm import MIFGSM
from attacks.difgsm import DIFGSM
from attacks.dmifgsm import DMIFGSM
from attacks.svre import SVRE
from attacks.smer import SMER
from attacks.mi_cwa import MICWA

# Import Fusions
from fusion.simple_avg import SimpleAvg
from fusion.adaea import AdaEAFusion
from fusion.gcra import GCRA

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
EPS = 8/255
ALPHA = 2/255
STEPS = 10

class NormalizationWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(self, x):
        return self.model((x - self.mean) / self.std)

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu_id', type=str, default='0')
    parser.add_argument('--victim', type=str, required=True)
    parser.add_argument('--attack_method', type=str, required=True) # e.g. DI-MI-FGSM
    parser.add_argument('--fusion_strategy', type=str, default='SimpleAvg') # e.g. SMER, G-CRA
    parser.add_argument('--model_type', type=str, default='ncl', choices=['ncl', 'standard'])
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--max_samples', type=int, default=1000)
    parser.add_argument('--save_dir', type=str, default='logs/ncl_results')
    parser.add_argument('--data_dir', type=str, default="./data/imagenet/val")
    return parser.parse_args()

def load_source_models(model_type):
    print(f">>> Loading Source Models ({model_type})...")
    models = []
    configs = [('ResNet-18', 'resnet18.a1_in1k'), ('Inception-v3', 'inception_v3.tv_in1k'),
               ('ViT-Tiny', 'vit_tiny_patch16_224.augreg_in21k'), ('DeiT-Tiny', 'deit_tiny_patch16_224.fb_in1k')]
    base_path = "checkpoints/imagenet/ncl"
    for key, timm_name in configs:
        if model_type == 'ncl':
            pth_path = os.path.join(base_path, f"{key}_ncl.pth")
            net = timm.create_model(timm_name, pretrained=False, num_classes=1000)
            net = NormalizationWrapper(net)
            net.model.load_state_dict(torch.load(pth_path, map_location='cpu'))
        else:
            net = timm.create_model(timm_name, pretrained=True, num_classes=1000)
            net = NormalizationWrapper(net)
        net.to(DEVICE).eval()
        models.append(net)
    return models

def main():
    seed_everything(42) # 시드 고정 필수
    args = get_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    
    source_models = load_source_models(args.model_type)
    
    # Victim Load
    victim_map = {'ResNet-152': 'resnet152', 'DenseNet-201': 'densenet201', 'ViT-B': 'vit_base_patch16_224', 'Swin-B': 'swin_base_patch4_window7_224'}
    victim_model = timm.create_model(victim_map.get(args.victim, args.victim), pretrained=True).to(DEVICE).eval()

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

    # --- Strategy Setup ---
    if args.fusion_strategy in ['SMER', 'SVRE', 'CWA']:
        fusion = None
        # Standalone 공격들도 kwargs를 통해 prob를 받음 -> BaseAttack에서 처리
        if args.fusion_strategy == 'SMER':
            # SMER 내부에서 use_di 대신 self.di(p=prob)를 쓰게 됨
            attacker = SMER(source_models, **kwargs)
        elif args.fusion_strategy == 'SVRE':
            attacker = SVRE(source_models, **kwargs)
        elif args.fusion_strategy == 'CWA':
            attacker = MICWA(source_models, **kwargs)
            
    else: # Fusion (AdaEA, G-CRA)
        if args.fusion_strategy == 'AdaEA':
            fusion = AdaEAFusion(beta=10.0)
        elif args.fusion_strategy == 'G-CRA':
            fusion = GCRA(source_models, DEVICE)
        else:
            fusion = SimpleAvg(source_models, DEVICE)
            
        fusion.models = source_models
        fusion.device = DEVICE
        
        # Base Attack 생성 (여기서 kwargs의 prob가 들어감)
        if 'DI' in args.attack_method:
             if 'MI' in args.attack_method: 
                 attacker = DMIFGSM(fusion, **kwargs)
             else:
                 attacker = DIFGSM(fusion, **kwargs)
        else:
             attacker = MIFGSM(fusion, **kwargs)

    # Run Loop
    transform = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    dataset = datasets.ImageFolder(args.data_dir, transform=transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)

    total, success = 0, 0
    pbar = tqdm(loader, total=min(len(loader), args.max_samples // args.batch_size))
    for images, labels in pbar:
        if total >= args.max_samples: break
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        
        if fusion:
            adv_images = attacker.run(images, labels)
        else:
            adv_images = attacker.forward(images, labels) # Standalone
        
        with torch.no_grad():
            preds = victim_model(adv_images).argmax(dim=1)
            success += (preds != labels).sum().item()
            total += labels.size(0)
        pbar.set_description(f"ASR: {100*success/total:.2f}%")

    # Save
    save_base = f"logs/{args.model_type}_results"
    os.makedirs(os.path.join(save_base, args.victim), exist_ok=True)
    res = {'victim': args.victim, 'attack': args.attack_method, 'fusion': args.fusion_strategy, 
           'model_type': args.model_type, 'asr': 100*success/total}
    with open(os.path.join(save_base, args.victim, f"{args.attack_method}_{args.fusion_strategy}.json"), 'w') as f:
        json.dump(res, f, indent=4)
    print(f"✅ Saved: {res['asr']:.2f}%")

if __name__ == "__main__":
    main()