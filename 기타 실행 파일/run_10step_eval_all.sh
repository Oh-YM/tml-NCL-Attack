#!/bin/bash

# ==========================================================
#  10-Step Fast Evaluation (Vanilla Weights)
#  - Targets: Standard + 4 Mild NCL Variants
# ==========================================================

BASES=("I-FGSM" "MI-FGSM" "DI-MI-FGSM")
VICTIMS=("ViT-B" "PiT-B" "CaiT-S" "ViS" "DeiT-B" "TNT-S" "LeViT" "ConV" "Swin-B" "RN50" "RN152" "DN201" "DN169" "VGG16" "VGG19" "WRN101" "BiT50")

SAVE_DIR="logs/final_results_10step"

run_eval() {
    local GPU_ID=$1
    local MODEL_TYPE=$2
    local CKPT_DIR=$3
    shift 3
    local FUSIONS=("$@")

    for fusion in "${FUSIONS[@]}"; do
        for base in "${BASES[@]}"; do
            for victim in "${VICTIMS[@]}"; do
                
                if [ "$MODEL_TYPE" == "standard" ]; then
                    CKPT_NAME="Standard_Pretrained"
                    EXTRA_ARGS=""
                else
                    CKPT_NAME=$(basename "$CKPT_DIR")
                    EXTRA_ARGS="--checkpoint_dir ${CKPT_DIR}"
                fi
                
                LOG_DIR="${SAVE_DIR}/${CKPT_NAME}_logs"
                JSON_FILE="${SAVE_DIR}/${CKPT_NAME}/${victim}_${fusion}_${base}.json"
                
                mkdir -p "$LOG_DIR"
                LOG_FILE="${LOG_DIR}/${victim}_${fusion}_${base}.log"
                
                if [ -f "$JSON_FILE" ]; then
                     echo "    [GPU ${GPU_ID}] Skip: ${CKPT_NAME} | ${fusion} + ${base} -> ${victim}"
                     continue
                fi

                echo "    [GPU ${GPU_ID}] Eval: ${CKPT_NAME} | ${fusion} + ${base} -> ${victim}"
                
                CUDA_VISIBLE_DEVICES=${GPU_ID} python main.py --gpu_id 0 --model_type "${MODEL_TYPE}" --victim "${victim}" --fusion_strategy "${fusion}" --attack_method "${base}" --save_dir "${SAVE_DIR}" ${EXTRA_ARGS} > "${LOG_FILE}" 2>&1
            done
        done
    done
}

# GPU 분배 (연산 시간에 따른 로드 밸런싱)
FUSIONS_GPU0=("SimpleAvg" "AdaEA")
FUSIONS_GPU1=("SVRE")
FUSIONS_GPU2=("SMER")
FUSIONS_GPU3=("NAMEA")

run_gpu_jobs() {
    local GPU_ID=$1
    shift 1
    local FUSION_LIST=("$@")
    
    # 1. Standard (베이스라인)
    echo ">>> [GPU ${GPU_ID}] 1/5: Standard Model..."
    run_eval ${GPU_ID} "standard" "" "${FUSION_LIST[@]}"
    
    # 2. Mild NCL 1 (LR=1e-5)
    echo ">>> [GPU ${GPU_ID}] 2/5: Mild NCL (LR=1e-5)..."
    run_eval ${GPU_ID} "tuning" "checkpoints/retrain/gaussian_L0.5_K20.0_mild" "${FUSION_LIST[@]}"

    # 3. Mild NCL 2 (LR=5e-6)
    echo ">>> [GPU ${GPU_ID}] 3/5: Mild NCL (LR=5e-6)..."
    run_eval ${GPU_ID} "tuning" "checkpoints/retrain/gaussian_L0.5_K20.0_lr5e-6" "${FUSION_LIST[@]}"

    # 4. Mild NCL 3 (Sigma=10.0)
    echo ">>> [GPU ${GPU_ID}] 4/5: Mild NCL (Sigma=10.0)..."
    run_eval ${GPU_ID} "tuning" "checkpoints/retrain/gaussian_L0.5_K10.0_mild" "${FUSION_LIST[@]}"

    # 5. Mild NCL 4 (Lambda=0.2)
    echo ">>> [GPU ${GPU_ID}] 5/5: Mild NCL (Lambda=0.2)..."
    run_eval ${GPU_ID} "tuning" "checkpoints/retrain/gaussian_L0.2_K20.0_mild" "${FUSION_LIST[@]}"
    
    echo "✅ [GPU ${GPU_ID}] All Done!"
}

mkdir -p logs/jobs

# 4대 GPU 동시 실행
run_gpu_jobs 0 "${FUSIONS_GPU0[@]}" > logs/jobs/gpu0_10step_all.log 2>&1 &
run_gpu_jobs 1 "${FUSIONS_GPU1[@]}" > logs/jobs/gpu1_10step_all.log 2>&1 &
run_gpu_jobs 2 "${FUSIONS_GPU2[@]}" > logs/jobs/gpu2_10step_all.log 2>&1 &
run_gpu_jobs 3 "${FUSIONS_GPU3[@]}" > logs/jobs/gpu3_10step_all.log 2>&1 &

wait
echo "🎉 10-Step Evaluation for ALL Models Finished!"