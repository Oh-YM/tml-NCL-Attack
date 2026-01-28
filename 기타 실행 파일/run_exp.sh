#!/bin/bash
EXP_SCRIPT="run_experiment.py"

# ★ 타겟 모델 변경 (Standard 6종)
VICTIMS=("ResNet-50" "WRN101-2" "BiT-50" "ViT-B" "DeiT-B" "Swin-T")
ATTACKS=("PGD")

mkdir -p logs/console_output_pgd

echo "🚀 Starting PGD-Only Evaluation (Standard Victims)..."

run_exp() {
    local gpu_id=$1
    shift
    local victims=("$@") # 인자로 받은 모델 리스트
    
    for victim in "${victims[@]}"; do
        for attack in "${ATTACKS[@]}"; do
            echo "[GPU $gpu_id] $victim - $attack"
            CUDA_VISIBLE_DEVICES=$gpu_id python $EXP_SCRIPT \
                --victim "$victim" \
                --attack_method "$attack" \
                --max_samples 1000 \
                --batch_size 16 \
                --dataset_path "./data/imagenet" > "logs/console_output_pgd/PGD_${victim}.log" 2>&1
        done
    done
}

# --- 병렬 실행 전략 (6개 모델 -> 4개 GPU 분배) ---

# GPU 0: ResNet-50, WRN101-2 (CNN 계열)
run_exp 0 "ResNet-50" "WRN101-2" &

# GPU 1: BiT-50 (Big Transfer)
run_exp 1 "BiT-50" &

# GPU 2: ViT-B, DeiT-B (Transformer 계열)
run_exp 2 "ViT-B" "DeiT-B" &

# GPU 3: Swin-T (Transformer 계열)
run_exp 3 "Swin-T" &

wait
echo "✅ PGD Experiments (Standard Victims) Finished!"