import argparse
import json
import torch
import os
from tqdm import tqdm

# 모듈 임포트
from utils import seed_everything, load_source_models, load_victim, load_data
from attackers import SingleLoopAttacker, DoubleLoopAttacker

def main():
    parser = argparse.ArgumentParser()
    # ★ 경로 수정: '../data' -> './data'
    parser.add_argument('--dataset_path', default='./data/imagenet')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--max_samples', type=int, default=1000)
    parser.add_argument('--victim', type=str, default='Adv-ResNet50')
    parser.add_argument('--attack_method', type=str, default='MI-FGSM')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    loader = load_data(args)
    victim = load_victim(args.victim, device)
    
    # 실험 조합 (Standard, EAT, NCL)
    configs = []
    configs.append({'train': 'EAT', 'fusion': 'SimpleAvg', 'drf': False})
    for train_m in ['Standard', 'NCL']:
        configs.append({'train': train_m, 'fusion': 'SimpleAvg', 'drf': False})
        configs.append({'train': train_m, 'fusion': 'AdaEA', 'drf': False})
        configs.append({'train': train_m, 'fusion': 'AdaEA', 'drf': True})
        configs.append({'train': train_m, 'fusion': 'SVRE', 'drf': False})
        configs.append({'train': train_m, 'fusion': 'WA-S-SVRE', 'drf': False})

    results = {}
    print(f"=== Exp: {args.victim} / {args.attack_method} ===")

    for cfg in configs:
        train_m = cfg['train']
        fusion = cfg['fusion']
        use_drf = cfg['drf']
        
        drf_tag = "(DRF)" if use_drf else "(NoDRF)" if fusion == 'AdaEA' else ""
        exp_name = f"{train_m}_{fusion}{drf_tag}"
        
        print(f">> Running: {exp_name}")
        src_models = load_source_models(train_m, device)

        if fusion in ['SimpleAvg', 'AdaEA']:
            atk = SingleLoopAttacker(src_models, fusion_mode=fusion, use_drf=use_drf, method=args.attack_method)
        else:
            atk = DoubleLoopAttacker(src_models, fusion_mode=fusion, method=args.attack_method)
        
        correct, fooled = 0, 0
        for x, y in tqdm(loader, desc=exp_name, leave=False):
            x, y = x.to(device), y.to(device)
            with torch.no_grad(): acc = (victim(x).argmax(1) == y)
            if acc.sum() == 0: continue
            
            adv = atk.attack(x[acc], y[acc])
            with torch.no_grad(): 
                fooled += (victim(adv).argmax(1) != y[acc]).sum().item()
            correct += acc.sum().item()
            
        asr = (fooled / correct * 100) if correct > 0 else 0
        print(f"[{exp_name}] ASR: {asr:.2f}%")
        results[exp_name] = asr

    os.makedirs(f"logs/final_exp", exist_ok=True)
    with open(f"logs/final_exp/{args.victim}_{args.attack_method}.json", "w") as f:
        json.dump(results, f)

if __name__ == "__main__":
    main()