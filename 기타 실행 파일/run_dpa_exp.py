import argparse
import json
import torch
import os
from tqdm import tqdm
from utils import seed_everything, load_source_models, load_victim, load_data
from attackers import DoubleLoopAttacker

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_path', default='./data/imagenet')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--max_samples', type=int, default=500) # 튜닝이므로 샘플 수 줄여서 빠르게
    parser.add_argument('--victim', type=str, default='Adv-ResNet50')
    parser.add_argument('--attack_method', type=str, default='MI-FGSM')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    loader = load_data(args)
    victim = load_victim(args.victim, device)
    src_models = load_source_models('NCL', device)
    
    # ★ DPA 강도(std) 후보군 설정 (0.0은 베이스라인)
    # 0.001이 너무 셌을 수 있으므로 더 작은 값 위주로 탐색
    std_candidates = [0.0, 0.0001, 0.0005, 0.001, 0.002, 0.005]
    
    results = {}
    print(f"=== DPA Hyperparameter Tuning (Victim: {args.victim}) ===")

    for std in std_candidates:
        if std == 0.0:
            exp_name = "Baseline (No DPA)"
            use_dpa = False
        else:
            exp_name = f"DPA (std={std})"
            use_dpa = True
            
        print(f">> Running: {exp_name}")
        
        atk = DoubleLoopAttacker(src_models, fusion_mode='WA-S-SVRE', method=args.attack_method)
        atk.use_dpa = use_dpa
        atk.dpa_std = std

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
        results[f"std_{std}"] = asr

    # 결과 저장
    with open(f"logs/dpa_tuning_{args.victim}.json", "w") as f:
        json.dump(results, f, indent=4)
        
    print("\n=== Tuning Results ===")
    print(json.dumps(results, indent=4))

if __name__ == "__main__":
    main()