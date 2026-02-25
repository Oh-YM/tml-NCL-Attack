#!/bin/bash

# ==========================================================
#  [20 Epochs] Sequential Runner: ERM -> Margin NCL
#  (Head Random Init: OFF, Warm-up: 0, LR: 8e-5)
# ==========================================================

# 1. WandB API Key 환경 변수 등록
export WANDB_API_KEY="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"

echo "==================================================="
echo "🚀 1. Starting Hetero ERM (20 Epochs, No NCL, LR: 8e-5)"
echo "==================================================="

WANDB_NAME="Hetero_ERM_20Ep_NoHeadReset" python train_ncl_transfer.py \
    --wandb_project "G-NCL-Transfer-Study" \
    --save_dir "./experiments_results/Hetero_ERM_20Ep" \
    --method "margin" \
    --lambda_ncl 0.0 \
    --warmup_epochs 0 \
    --lr 8e-5 \
    --epochs 20 \
    --batch_size 32 \
    --seed 42

echo "✅ Hetero ERM (20 Epochs) Finished successfully!"
echo "---------------------------------------------------"


echo "==================================================="
echo "🚀 2. Starting Hetero Margin NCL (20 Epochs, Tau=-0.05, LR: 8e-5)"
echo "==================================================="

WANDB_NAME="Hetero_Margin_20Ep_NoHeadReset" python train_ncl_transfer.py \
    --wandb_project "G-NCL-Transfer-Study" \
    --save_dir "./experiments_results/Hetero_Margin_20Ep" \
    --method "margin" \
    --lambda_ncl 0.5 \
    --tau -0.05 \
    --warmup_epochs 0 \
    --lr 8e-5 \
    --epochs 20 \
    --batch_size 32 \
    --seed 42

echo "✅ Hetero Margin NCL (20 Epochs) Finished successfully!"
echo "==================================================="
echo "🎉 All Sequential Jobs Completed!"