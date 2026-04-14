#!/bin/bash

# ==========================================================
#  [Vanilla Baseline] Pure Pre-trained Ensemble Evaluation
#  (model_type: standard)
# ==========================================================

FUSIONS=("SimpleAvg" "AdaEA" "SVRE" "SMER" "NAMEA")
BASES=("I-FGSM" "MI-FGSM" "DI-MI-FGSM")

VICTIMS=(
    "ViT-B" "PiT-B" "CaiT-S" "ViS" "DeiT-B" "TNT-S" "LeViT" "ConV" "Swin-B"
    "RN50" "RN152" "DN201" "DN169" "VGG16" "VGG19" "WRN101" "BiT50"
)

BATCH_SIZE=32
MAX_SAMPLES=1000

LOG_PREFIX="Vanilla_Standard"
echo ">>> Start Evaluation for ${LOG_PREFIX}..."

for fusion in "${FUSIONS[@]}"; do
    for base in "${BASES[@]}"; do
        for victim in "${VICTIMS[@]}"; do
            
            LOG_DIR="logs/final_results/${LOG_PREFIX}_logs"
            mkdir -p "$LOG_DIR"
            LOG_FILE="${LOG_DIR}/${victim}_${fusion}_${base}.log"
            
            # [수정됨] model_type을 standard로 변경하고 checkpoint_dir 생략!
            CUDA_VISIBLE_DEVICES=0 python main.py \
                --gpu_id 0 \
                --model_type "standard" \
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

echo "🎉 Vanilla Standard Evaluation Completed!"