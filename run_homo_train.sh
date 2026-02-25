#!/bin/bash

# WandB API Key 설정
export WANDB_API_KEY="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"

echo "🚀 [1/2] Homogeneous ERM (Baseline) 학습을 시작합니다..."
WANDB_NAME="Homo_ERM_Baseline" python train_ncl_transfer.py \
    --wandb_project "G-NCL-Homo-Study" \
    --save_dir "./experiments_results/Homo_ERM" \
    --method "margin" \
    --lambda_ncl 0.0 \
    --tau -0.05 \
    --warmup_epochs 0 \
    --epochs 8 \
    --batch_size 32 \
    --seed 42

echo "🚀 [2/2] Homogeneous Margin NCL 학습을 시작합니다..."
WANDB_NAME="Homo_Margin_T0.05" python train_ncl_transfer.py \
    --wandb_project "G-NCL-Homo-Study" \
    --save_dir "./experiments_results/Homo_Margin" \
    --method "margin" \
    --lambda_ncl 0.5 \
    --tau -0.05 \
    --warmup_epochs 2 \
    --epochs 8 \
    --batch_size 32 \
    --seed 42

echo "🎉 동종 앙상블(Homo) 연속 학습이 모두 완료되었습니다!"