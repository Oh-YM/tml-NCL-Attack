#!/bin/bash

# ==========================================================
#  [Resume] 8 Epochs -> 20 Epochs (Head Init ON)
#  (ERM Baseline & Margin NCL)
# ==========================================================

export WANDB_API_KEY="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"

echo "==================================================="
echo "🚀 1. Resuming ERM Baseline (Epoch 8 -> 20)"
echo "==================================================="

WANDB_NAME="Hetero_ERM_Resume_8to20" python train_ncl_transfer.py \
    --wandb_project "G-NCL-Transfer-Study" \
    --save_dir "./experiments_results/ERM_Baseline" \
    --method "gaussian" \
    --lambda_ncl 0.0 \
    --warmup_epochs 2 \
    --lr 1e-4 \
    --epochs 20 \
    --batch_size 32 \
    --seed 42

echo "✅ ERM Baseline Resume Finished!"
echo "---------------------------------------------------"


echo "==================================================="
echo "🚀 2. Resuming Margin NCL (Epoch 8 -> 20)"
echo "==================================================="

WANDB_NAME="Hetero_Margin_Resume_8to20" python train_ncl_transfer.py \
    --wandb_project "G-NCL-Transfer-Study" \
    --save_dir "./experiments_results/G-NCL_Margin" \
    --method "margin" \
    --lambda_ncl 0.5 \
    --tau -0.05 \
    --warmup_epochs 2 \
    --lr 1e-4 \
    --epochs 20 \
    --batch_size 32 \
    --seed 42

echo "🎉 All Resume Jobs Completed!"