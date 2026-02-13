#!/bin/bash

# ==========================================================
#  [Fixed] NCL Experiment Runner (2 Jobs per GPU)
# ==========================================================

# 1. 체크포인트 경로
CKPT_HYBRID="checkpoints/retrain/hybrid_L0.5_S1.0_T0.2"
CKPT_MARGIN="checkpoints/retrain/margin_L0.5_T0.2"
CKPT_SHIELD="checkpoints/retrain/soft_shield_L0.5_S1.0"
CKPT_GAUSS="checkpoints/retrain/gaussian_L0.5_K20.0"

# 2. 공격 설정
FUSIONS_A=("SimpleAvg" "AdaEA")
FUSIONS_B=("SVRE" "SMER" "NAMEA")
BASES=("I-FGSM" "MI-FGSM" "DI-MI-FGSM")

# 3. Victim 모델 리스트
VICTIMS=(
    "ViT-B" "PiT-B" "CaiT-S" "ViS" "DeiT-B" "TNT-S" "LeViT" "ConV" "Swin-B"
    "RN50" "RN152" "DN201" "DN169" "VGG16" "VGG19" "WRN101" "BiT50"
)

# ------------------------------------------------------------------
#  함수: 지정된 Fusion 목록에 대해서만 실험 수행
# ------------------------------------------------------------------
run_partial_experiment() {
    local GPU_ID=$1
    local CKPT_PATH=$2
    local LOG_PREFIX=$3
    local JOB_NAME=$4
    shift 4
    local FUSION_LIST=("$@")

    echo ">>> [GPU ${GPU_ID}] Start ${JOB_NAME} (${#FUSION_LIST[@]} Fusions) for ${LOG_PREFIX}..."

    for fusion in "${FUSION_LIST[@]}"; do
        for base in "${BASES[@]}"; do
            for victim in "${VICTIMS[@]}"; do
                
                LOG_DIR="logs/final_results/${LOG_PREFIX}"
                mkdir -p "$LOG_DIR"
                LOG_FILE="${LOG_DIR}/${victim}_${fusion}_${base}.log"
                
                if [ -f "$LOG_FILE" ]; then
                   if grep -q "Experiment Done" "$LOG_FILE"; then
                       echo "    [GPU ${GPU_ID}-${JOB_NAME}] Skip ${victim} (Done)"
                       continue
                   fi
                fi

                echo "    [GPU ${GPU_ID}-${JOB_NAME}] Eval: ${fusion} + ${base} -> ${victim}"
                
                # [핵심 수정] CUDA_VISIBLE_DEVICES를 Python 실행 전에 선언
                # Python 내부에서는 무조건 0번 GPU로 인식하게 만듦 (--gpu_id 0)
                CUDA_VISIBLE_DEVICES=${GPU_ID} python main.py \
                    --gpu_id 0 \
                    --checkpoint_dir "${CKPT_PATH}" \
                    --model_type tuning \
                    --victim "${victim}" \
                    --fusion_strategy "${fusion}" \
                    --attack_method "${base}" \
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

# 로그 폴더 생성
mkdir -p logs/jobs

# === GPU 0: Hybrid ===
if [ -d "$CKPT_HYBRID" ]; then
    run_partial_experiment 0 "$CKPT_HYBRID" "Hybrid" "JobA" "${FUSIONS_A[@]}" > logs/jobs/gpu0_jobA.log 2>&1 &
    run_partial_experiment 0 "$CKPT_HYBRID" "Hybrid" "JobB" "${FUSIONS_B[@]}" > logs/jobs/gpu0_jobB.log 2>&1 &
fi

# === GPU 1: Margin ===
if [ -d "$CKPT_MARGIN" ]; then
    run_partial_experiment 1 "$CKPT_MARGIN" "Margin" "JobA" "${FUSIONS_A[@]}" > logs/jobs/gpu1_jobA.log 2>&1 &
    run_partial_experiment 1 "$CKPT_MARGIN" "Margin" "JobB" "${FUSIONS_B[@]}" > logs/jobs/gpu1_jobB.log 2>&1 &
fi

# === GPU 2: Soft Shield ===
if [ -d "$CKPT_SHIELD" ]; then
    run_partial_experiment 2 "$CKPT_SHIELD" "SoftShield" "JobA" "${FUSIONS_A[@]}" > logs/jobs/gpu2_jobA.log 2>&1 &
    run_partial_experiment 2 "$CKPT_SHIELD" "SoftShield" "JobB" "${FUSIONS_B[@]}" > logs/jobs/gpu2_jobB.log 2>&1 &
fi

# === GPU 3: Gaussian ===
if [ -d "$CKPT_GAUSS" ]; then
    run_partial_experiment 3 "$CKPT_GAUSS" "Gaussian" "JobA" "${FUSIONS_A[@]}" > logs/jobs/gpu3_jobA.log 2>&1 &
    run_partial_experiment 3 "$CKPT_GAUSS" "Gaussian" "JobB" "${FUSIONS_B[@]}" > logs/jobs/gpu3_jobB.log 2>&1 &
fi

wait
echo "🎉 All Parallel Experiments Completed!"