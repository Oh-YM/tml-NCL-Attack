#!/bin/bash

# ==========================================================
#  [20 Epochs] 4 GPUs x 2 Tasks = 8 Evaluations Runner
# ==========================================================

# 1. 공격 설정 (파서가 인식할 수 있도록 SimpleAvg 사용)
FUSIONS=("SimpleAvg" "AdaEA" "SVRE" "SMER" "NAMEA")
BASES=("I-FGSM" "MI-FGSM" "DI-MI-FGSM")

# 2. Victim 모델 리스트 (총 17개)
VICTIMS=(
    "ViT-B" "PiT-B" "CaiT-S" "ViS" "DeiT-B" "TNT-S" "LeViT" "ConV" "Swin-B"
    "RN50" "RN152" "DN201" "DN169" "VGG16" "VGG19" "WRN101" "BiT50"
)

BATCH_SIZE=32
MAX_SAMPLES=1000

# ------------------------------------------------------------------
#  함수: 단일 에폭 평가 실행기
# ------------------------------------------------------------------
run_eval_task() {
    local GPU_ID=$1
    local CKPT_PATH=$2
    local LOG_PREFIX=$3   
    
    echo ">>> [GPU ${GPU_ID}] Start Evaluation for ${LOG_PREFIX}..."

    for fusion in "${FUSIONS[@]}"; do
        for base in "${BASES[@]}"; do
            for victim in "${VICTIMS[@]}"; do
                
                LOG_DIR="logs/final_results/${LOG_PREFIX}"
                mkdir -p "$LOG_DIR"
                LOG_FILE="${LOG_DIR}/${victim}_${fusion}_${base}.log"
                
                CUDA_VISIBLE_DEVICES=${GPU_ID} python main.py \
                    --gpu_id 0 \
                    --checkpoint_dir "${CKPT_PATH}" \
                    --model_type "tuning" \
                    --victim "${victim}" \
                    --fusion_strategy "${fusion}" \
                    --attack_method "${base}" \
                    --batch_size ${BATCH_SIZE} \
                    --max_samples ${MAX_SAMPLES} \
                    --save_dir "logs/final_results" \
                    > "${LOG_FILE}" 2>&1
            done
        done
    done
    echo "✅ [GPU ${GPU_ID}] Finished Evaluation for ${LOG_PREFIX}"
}

# ------------------------------------------------------------------
#  병렬 & 순차 실행 (GPU별로 2개씩 순차 진행)
# ------------------------------------------------------------------
mkdir -p logs/jobs

echo "🚀 Starting 8 Evaluation Tasks across 4 GPUs..."

# [GPU 0] Margin 5 -> Margin 10
(
    run_eval_task 0 "./experiments_results/Hetero_Margin_20Ep/epoch_5" "Margin_Ep5"
    run_eval_task 0 "./experiments_results/Hetero_Margin_20Ep/epoch_10" "Margin_Ep10"
) > logs/jobs/gpu0_margin_5_10.log 2>&1 &

# [GPU 1] ERM 5 -> ERM 10
(
    run_eval_task 1 "./experiments_results/Hetero_ERM_20Ep/epoch_5" "ERM_Ep5"
    run_eval_task 1 "./experiments_results/Hetero_ERM_20Ep/epoch_10" "ERM_Ep10"
) > logs/jobs/gpu1_erm_5_10.log 2>&1 &

# [GPU 2] Margin 15 -> Margin 20
(
    run_eval_task 2 "./experiments_results/Hetero_Margin_20Ep/epoch_15" "Margin_Ep15"
    run_eval_task 2 "./experiments_results/Hetero_Margin_20Ep/epoch_20" "Margin_Ep20"
) > logs/jobs/gpu2_margin_15_20.log 2>&1 &

# [GPU 3] ERM 15 -> ERM 20 (오타 수정 반영)
(
    run_eval_task 3 "./experiments_results/Hetero_ERM_20Ep/epoch_15" "ERM_Ep15"
    run_eval_task 3 "./experiments_results/Hetero_ERM_20Ep/epoch_20" "ERM_Ep20"
) > logs/jobs/gpu3_erm_15_20.log 2>&1 &

wait
echo "🎉 All 8 Tasks (4 GPUs) Evaluations Completed!"