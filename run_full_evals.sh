#!/bin/bash

# ==========================================================
#  [Final] ERM vs Spatial Evaluation Runner (2 Jobs per GPU)
# ==========================================================

# 1. 체크포인트 경로 (우리가 방금 학습한 4개 세팅)
CKPT_ERM4="./experiments_results/ERM_Baseline/epoch_4"
CKPT_ERM8="./experiments_results/ERM_Baseline/epoch_8"
CKPT_SPA4="./experiments_results/G-NCL_Spatial/epoch_4"
CKPT_SPA8="./experiments_results/G-NCL_Spatial/epoch_8"

# 2. 공격 설정 (JobA, JobB 분할)
FUSIONS_A=("SimpleAvg" "AdaEA")
FUSIONS_B=("SVRE" "SMER" "NAMEA")
BASES=("I-FGSM" "MI-FGSM" "DI-MI-FGSM")

# 3. Victim 모델 리스트 (ViTs & CNNs 총 17개)
VICTIMS=(
    "ViT-B" "PiT-B" "CaiT-S" "ViS" "DeiT-B" "TNT-S" "LeViT" "ConV" "Swin-B"
    "RN50" "RN152" "DN201" "DN169" "VGG16" "VGG19" "WRN101" "BiT50"
)

# 4. 평가 하이퍼파라미터 (GPU당 2개 프로세스가 도므로 배치 사이즈 16 권장)
BATCH_SIZE=32
MAX_SAMPLES=1000

# ------------------------------------------------------------------
#  함수: 지정된 Fusion 목록에 대해서만 실험 수행
# ------------------------------------------------------------------
run_partial_experiment() {
    local GPU_ID=$1
    local CKPT_PATH=$2
    local MODEL_TYPE=$3   # 'erm' 또는 'spatial' (체크포인트 로드용)
    local LOG_PREFIX=$4   # 로그 폴더 이름
    local JOB_NAME=$5
    shift 5
    local FUSION_LIST=("$@")

    echo ">>> [GPU ${GPU_ID}] Start ${JOB_NAME} (${#FUSION_LIST[@]} Fusions) for ${LOG_PREFIX}..."

    for fusion in "${FUSION_LIST[@]}"; do
        for base in "${BASES[@]}"; do
            for victim in "${VICTIMS[@]}"; do
                
                LOG_DIR="logs/final_results/${LOG_PREFIX}"
                mkdir -p "$LOG_DIR"
                LOG_FILE="${LOG_DIR}/${victim}_${fusion}_${base}.log"
                
                # [선택] 중간에 끊겼을 때를 대비한 스킵 로직 (필요시 활성화)
                # if [ -f "$LOG_FILE" ]; then
                #     echo "    [GPU ${GPU_ID}-${JOB_NAME}] Skip ${victim}_${fusion}_${base} (Log exists)"
                #     continue
                # fi

                echo "    [GPU ${GPU_ID}-${JOB_NAME}] Eval: ${fusion} + ${base} -> ${victim}"
                
                CUDA_VISIBLE_DEVICES=${GPU_ID} python main.py \
                    --gpu_id 0 \
                    --checkpoint_dir "${CKPT_PATH}" \
                    --model_type "${MODEL_TYPE}" \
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
    echo "✅ [GPU ${GPU_ID}] Finished ${JOB_NAME} for ${LOG_PREFIX}"
}

# ------------------------------------------------------------------
#  병렬 실행 (GPU당 2개씩, 총 8개 작업)
# ------------------------------------------------------------------

# 메인 관리 로그 폴더 생성
mkdir -p logs/jobs

# === GPU 0: ERM Baseline (Epoch 4) ===
if [ -d "$CKPT_ERM4" ]; then
    run_partial_experiment 0 "$CKPT_ERM4" "erm" "ERM_Ep4" "JobA" "${FUSIONS_A[@]}" > logs/jobs/gpu0_jobA.log 2>&1 &
    run_partial_experiment 0 "$CKPT_ERM4" "erm" "ERM_Ep4" "JobB" "${FUSIONS_B[@]}" > logs/jobs/gpu0_jobB.log 2>&1 &
fi

# === GPU 1: ERM Baseline (Epoch 8) ===
if [ -d "$CKPT_ERM8" ]; then
    run_partial_experiment 1 "$CKPT_ERM8" "erm" "ERM_Ep8" "JobA" "${FUSIONS_A[@]}" > logs/jobs/gpu1_jobA.log 2>&1 &
    run_partial_experiment 1 "$CKPT_ERM8" "erm" "ERM_Ep8" "JobB" "${FUSIONS_B[@]}" > logs/jobs/gpu1_jobB.log 2>&1 &
fi

# === GPU 2: Spatial NCL (Epoch 4) ===
if [ -d "$CKPT_SPA4" ]; then
    run_partial_experiment 2 "$CKPT_SPA4" "spatial" "Spatial_Ep4" "JobA" "${FUSIONS_A[@]}" > logs/jobs/gpu2_jobA.log 2>&1 &
    run_partial_experiment 2 "$CKPT_SPA4" "spatial" "Spatial_Ep4" "JobB" "${FUSIONS_B[@]}" > logs/jobs/gpu2_jobB.log 2>&1 &
fi

# === GPU 3: Spatial NCL (Epoch 8) ===
if [ -d "$CKPT_SPA8" ]; then
    run_partial_experiment 3 "$CKPT_SPA8" "spatial" "Spatial_Ep8" "JobA" "${FUSIONS_A[@]}" > logs/jobs/gpu3_jobA.log 2>&1 &
    run_partial_experiment 3 "$CKPT_SPA8" "spatial" "Spatial_Ep8" "JobB" "${FUSIONS_B[@]}" > logs/jobs/gpu3_jobB.log 2>&1 &
fi

wait
echo "🎉 All Full Scale Evaluations Completed!"