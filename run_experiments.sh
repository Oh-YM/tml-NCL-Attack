#!/bin/bash

export WANDB_API_KEY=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

# 1. 실험 결과 저장 메인 디렉토리 생성
SAVE_ROOT="./experiments_results"
mkdir -p $SAVE_ROOT

# --------------------------------------------------------------------------
# 실험 1: ERM (Baseline) - GPU 0, 1 사용
# 람다를 0으로 설정하여 Warm-up 없이 순수하게 파인튜닝만 진행
# --------------------------------------------------------------------------
echo ">>> Starting Experiment 1: ERM (Baseline) on GPU 0, 1"
CUDA_VISIBLE_DEVICES=0,1 python train_ncl_transfer.py \
    --wandb_project "G-NCL-Transfer-Study" \
    --save_dir "$SAVE_ROOT/ERM_Baseline" \
    --method "gaussian" \
    --lambda_ncl 0.0 \
    --warmup_epochs 0 \
    --lr 1e-4 \
    --epochs 8 \
    --batch_size 32 \
    --seed 42 > erm_train.log 2>&1 &

# --------------------------------------------------------------------------
# 실험 2: G-NCL (Ours) - GPU 2, 3 사용
# 람다 0.1, 2에폭 웜업 적용하여 다양성 주입 파인튜닝 진행
# --------------------------------------------------------------------------
echo ">>> Starting Experiment 2: G-NCL (Proposed) on GPU 2, 3"
CUDA_VISIBLE_DEVICES=2,3 python train_ncl_transfer.py \
    --wandb_project "G-NCL-Transfer-Study" \
    --save_dir "$SAVE_ROOT/G-NCL_Ours" \
    --method "gaussian" \
    --lambda_ncl 0.1 \
    --warmup_epochs 2 \
    --lr 1e-4 \
    --sigma 20.0 \
    --epochs 8 \
    --batch_size 32 \
    --seed 42 > ncl_train.log 2>&1 &

echo ">>> Both experiments are running in the background."
echo ">>> Check 'erm_train.log' and 'ncl_train.log' for progress."
wait
echo ">>> All experiments finished!"