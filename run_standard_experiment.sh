#!/bin/bash

# ==========================================================
#  Standard Model Experiment Runner (4 GPUs Parallel)
# ==========================================================

# 1. 공격 설정
BASES=("I-FGSM" "MI-FGSM" "DI-MI-FGSM")

# 2. Victim 모델 리스트 (17종)
VICTIMS=(
    "ViT-B" "PiT-B" "CaiT-S" "ViS" "DeiT-B" "TNT-S" "LeViT" "ConV" "Swin-B"
    "RN50" "RN152" "DN201" "DN169" "VGG16" "VGG19" "WRN101" "BiT50"
)

# 3. GPU별 Fusion 할당 (속도 균형을 위해 분산)
# GPU 0: 연산량이 적은 기본 공격들
FUSIONS_GPU0=("SimpleAvg" "AdaEA")
# GPU 1~3: 연산량이 많은 공격들을 하나씩 전담
FUSIONS_GPU1=("SVRE")
FUSIONS_GPU2=("SMER")
FUSIONS_GPU3=("NAMEA")

# ------------------------------------------------------------------
#  함수: Standard 모델에 대해 할당된 Fusion 평가 수행
# ------------------------------------------------------------------
run_standard_split() {
    local GPU_ID=$1
    shift 1
    local FUSION_LIST=("$@")

    echo ">>> [GPU ${GPU_ID}] Start Standard Model Experiment (${#FUSION_LIST[@]} Fusions)..."

    for fusion in "${FUSION_LIST[@]}"; do
        for base in "${BASES[@]}"; do
            for victim in "${VICTIMS[@]}"; do
                
                # 로그 저장 폴더 (Standard 결과는 별도 폴더에 저장)
                LOG_DIR="logs/final_results/Standard"
                mkdir -p "$LOG_DIR"
                LOG_FILE="${LOG_DIR}/${victim}_${fusion}_${base}.log"
                
                # 중복 실행 방지
                if [ -f "$LOG_FILE" ]; then
                   if grep -q "Experiment Done" "$LOG_FILE"; then
                       echo "    [GPU ${GPU_ID}] Skip ${victim} (Done)"
                       continue
                   fi
                fi

                echo "    [GPU ${GPU_ID}] Eval: ${fusion} + ${base} -> ${victim}"
                
                # Python 실행 (Standard 모드, Checkpoint Dir 불필요)
                CUDA_VISIBLE_DEVICES=${GPU_ID} python main.py \
                    --gpu_id 0 \
                    --model_type standard \
                    --victim "${victim}" \
                    --fusion_strategy "${fusion}" \
                    --attack_method "${base}" \
                    --save_dir "logs/final_results" \
                    > "${LOG_FILE}" 2>&1
            done
        done
    done
    echo "✅ [GPU ${GPU_ID}] Finished Standard Experiment"
}

# ------------------------------------------------------------------
#  병렬 실행 시작
# ------------------------------------------------------------------

mkdir -p logs/jobs

# 각 GPU에 작업 할당
run_standard_split 0 "${FUSIONS_GPU0[@]}" > logs/jobs/std_gpu0.log 2>&1 &
run_standard_split 1 "${FUSIONS_GPU1[@]}" > logs/jobs/std_gpu1.log 2>&1 &
run_standard_split 2 "${FUSIONS_GPU2[@]}" > logs/jobs/std_gpu2.log 2>&1 &
run_standard_split 3 "${FUSIONS_GPU3[@]}" > logs/jobs/std_gpu3.log 2>&1 &

wait
echo "🎉 Standard Model Experiment Completed!"