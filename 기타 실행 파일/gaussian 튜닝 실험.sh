#!/bin/bash

# ==========================================================
#  [Final Fix] Gaussian NCL Hyperparameter Tuning
#  - 덮어쓰기 방지: 개별 실험마다 고유 폴더(--save_dir) 할당
# ==========================================================

# 공통 설정
BASE_SAVE_DIR="checkpoints/retrain"
EPOCHS=3
BATCH_SIZE=32  # 이전에 성공하셨던 32로 설정
LR=1e-4

# ------------------------------------------------------------------
#  학습 실행 함수
# ------------------------------------------------------------------
run_train() {
    local GPU_ID=$1
    local LAMBDA=$2
    local K_VAL=$3
    
    # 1. 고유 실험 이름 및 로그 경로 설정
    local EXP_NAME="gaussian_L${LAMBDA}_K${K_VAL}"
    local LOG_FILE="logs/${EXP_NAME}.log"
    
    # 2. [핵심 수정 사항] 덮어쓰기 방지를 위한 개별 저장 폴더 생성
    local TARGET_SAVE_DIR="${BASE_SAVE_DIR}/${EXP_NAME}"
    
    echo ">>> [GPU ${GPU_ID}] Starting Training: ${EXP_NAME}"
    echo "    (Saving to -> ${TARGET_SAVE_DIR})"
    
    mkdir -p logs
    mkdir -p "${TARGET_SAVE_DIR}" # 저장할 고유 폴더를 미리 생성합니다.

    # 3. Python 실행 시 TARGET_SAVE_DIR 전달
    python train_ncl_final.py \
        --gpu_id ${GPU_ID} \
        --method gaussian \
        --epochs ${EPOCHS} \
        --batch_size ${BATCH_SIZE} \
        --lr ${LR} \
        --save_dir "${TARGET_SAVE_DIR}" \
        --lambda_ncl ${LAMBDA} \
        --sigma ${K_VAL} \
        > "${LOG_FILE}" 2>&1

    echo "✅ [GPU ${GPU_ID}] Finished: ${EXP_NAME}"
}

# ------------------------------------------------------------------
#  실험 스케줄링 (GPU당 2개씩 순차 실행)
# ------------------------------------------------------------------

# === GPU 0 ===
( run_train 0 0.5 10.0; run_train 0 0.5 30.0 ) &

# === GPU 1 ===
( run_train 1 1.0 10.0; run_train 1 1.0 20.0 ) &

# === GPU 2 ===
( run_train 2 1.0 30.0; run_train 2 2.0 10.0 ) &

# === GPU 3 ===
( run_train 3 2.0 20.0; run_train 3 2.0 30.0 ) &

# 모든 백그라운드 작업 대기
wait
echo "🎉 All Gaussian Tuning Experiments Completed!"