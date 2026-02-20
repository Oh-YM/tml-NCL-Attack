#!/bin/bash

echo "🚀 Starting Parallel NCL Re-training (Fixed ViT-Tiny 1k)..."
echo "   - Epochs: 5"
echo "   - GPUs: 0, 1, 2, 3 (Parallel)"

# 공통 설정
EPOCHS=3       # [수정] 5 Epoch
BATCH_SIZE=32
LAMBDA=0.5
LR=0.00001

# ------------------------------------------------------------------
# [GPU 0] Hybrid NCL (Margin + Soft Shield)
# Tau=0.2, Sigma=1.0
echo ">>> [GPU 0] Launching Hybrid NCL..."
python train_ncl_final.py \
    --gpu_id 0 \
    --method hybrid \
    --save_dir checkpoints/retrain/hybrid_L0.5_S1.0_T0.2 \
    --lambda_ncl $LAMBDA \
    --sigma 1.0 \
    --tau 0.2 \
    --epochs $EPOCHS --lr $LR > logs/retrain_hybrid.log 2>&1 &

# ------------------------------------------------------------------
# [GPU 1] Margin NCL Only
# Tau=0.2
echo ">>> [GPU 1] Launching Margin NCL..."
python train_ncl_final.py \
    --gpu_id 1 \
    --method margin \
    --save_dir checkpoints/retrain/margin_L0.5_T0.2 \
    --lambda_ncl $LAMBDA \
    --tau 0.2 \
    --epochs $EPOCHS --lr $LR > logs/retrain_margin.log 2>&1 &

# ------------------------------------------------------------------
# [GPU 2] Soft Shield NCL Only
# Sigma=1.0
echo ">>> [GPU 2] Launching Soft Shield NCL..."
python train_ncl_final.py \
    --gpu_id 2 \
    --method soft_shield \
    --save_dir checkpoints/retrain/soft_shield_L0.5_S1.0 \
    --lambda_ncl $LAMBDA \
    --sigma 1.0 \
    --epochs $EPOCHS --lr $LR > logs/retrain_soft_shield.log 2>&1 &

# ------------------------------------------------------------------
# [GPU 3] Gaussian NCL
# k=20 (sigma 인자에 k값을 전달)
echo ">>> [GPU 3] Launching Gaussian NCL..."
python train_ncl_final.py \
    --gpu_id 3 \
    --method gaussian \
    --save_dir checkpoints/retrain/gaussian_L0.5_K20.0 \
    --lambda_ncl $LAMBDA \
    --sigma 20.0 \
    --epochs $EPOCHS --lr $LR > logs/retrain_gaussian.log 2>&1 &

# ------------------------------------------------------------------
# 모든 백그라운드 작업이 끝날 때까지 대기
echo "⏳ All jobs launched! Waiting for completion..."
wait
echo "🎉 All Parallel Re-training Completed!"