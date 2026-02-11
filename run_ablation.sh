#!/bin/bash

# 1. 안전한 시작 및 로그 폴더 생성
echo "🛑 Starting Ablation Study (Margin vs Soft Shield)..."

# [Ablation 전용 로그 경로]
LOG_DIR="logs/ablation"
TEMP_DIR="logs/ablation_temp"
CONSOLE_DIR="logs/ablation_console"

mkdir -p "${LOG_DIR}"
mkdir -p "${TEMP_DIR}"
mkdir -p "${CONSOLE_DIR}"

# 2. 실험 설정
# ---------------------------------------------------------
# [1] Ablation Checkpoints (사용자 지정 경로)
CKPT_MARGIN="checkpoints/tuning/margin_L0.5_T0.2"
CKPT_SHIELD="checkpoints/tuning/soft_shield_L0.5_S1.0"

# [2] Victim Models (17개) - SOTA 실험과 동일
# ViTs & Hybrids
trans_victims=("ViT-B" "PiT-B" "CaiT-S" "ViS" "DeiT-B" "TNT-S" "LeViT" "ConV" "Swin-B")
# CNNs
cnn_victims=("RN50" "RN152" "DN201" "DN169" "VGG16" "VGG19" "WRN101" "BiT50")

# 전체 합치기
victims=("${trans_victims[@]}" "${cnn_victims[@]}")

# [3] Attacks & Fusions - SOTA 실험과 동일
attacks=("I-FGSM" "MI-FGSM" "DI-MI-FGSM")
fusions=("SimpleAvg" "AdaEA" "SVRE" "SMER" "NAMEA")
# ---------------------------------------------------------

echo "=========================================================="
echo "🚀 Ablation Study Setup"
echo "   - Conditions: Margin Only vs Soft Shield Only"
echo "   - Total Experiments: 510 (2 types * 5 fusions * 3 attacks * 17 victims)"
echo "   - GPU Distribution: 4 GPUs (Parallel Execution)"
echo "=========================================================="

# [함수] 단일 실험 실행
run_single_eval() {
    gpu_id=$1
    victim=$2
    attack=$3
    fusion=$4
    ckpt_path=$5
    prefix=$6  # "Margin" 또는 "Shield"
    
    # 결과 파일명: 예) Margin_ViT-B_I-FGSM_NAMEA.json
    final_json="${LOG_DIR}/${prefix}_${victim}_${attack}_${fusion}.json"
    console_log="${CONSOLE_DIR}/${prefix}_${victim}_${attack}_${fusion}.log"
    
    # 이미 완료된 실험은 스킵
    if [ -f "${final_json}" ]; then return; fi
    
    echo "[GPU ${gpu_id}] START: ${prefix} | ${victim} | ${attack} | ${fusion}"
    
    temp_dir="${TEMP_DIR}/${prefix}_${victim}_${attack}_${fusion}"
    
    # main.py 실행
    # model_type='tuning'으로 설정하여 custom checkpoint 경로 사용
    CUDA_VISIBLE_DEVICES=${gpu_id} python -u main.py \
        --gpu_id ${gpu_id} \
        --victim ${victim} \
        --attack_method ${attack} \
        --fusion_strategy ${fusion} \
        --model_type tuning \
        --checkpoint_dir "${ckpt_path}" \
        --batch_size 32 \
        --max_samples 1000 \
        --save_dir "${temp_dir}" \
        > "${console_log}" 2>&1
        
    # 결과 이동
    src_json="${temp_dir}/${victim}/${attack}_${fusion}.json"
    if [ -f "${src_json}" ]; then
        mv "${src_json}" "${final_json}"
        rm -rf "${temp_dir}"
    fi
}

# [함수] GPU 작업 처리기 (병렬 처리)
process_gpu_tasks() {
    gpu_id=$1
    shift
    tasks=("$@")
    total=${#tasks[@]}
    
    # 2개씩 병렬 실행
    for ((i=0; i<total; i+=2)); do
        task1="${tasks[i]}"
        task2="${tasks[i+1]}"
        
        # 구분자 '|'로 분리: victim|attack|fusion|ckpt_path|prefix
        if [ -n "$task1" ]; then
            IFS='|' read -r v a f c p <<< "$task1"
            run_single_eval $gpu_id "$v" "$a" "$f" "$c" "$p" &
        fi
        
        if [ -n "$task2" ]; then
            IFS='|' read -r v a f c p <<< "$task2"
            run_single_eval $gpu_id "$v" "$a" "$f" "$c" "$p" &
        fi
        
        wait
    done
}

# [스케줄링] 작업 분배
echo ">>> Distributing tasks..."
tasks_0=(); tasks_1=(); tasks_2=(); tasks_3=()
count=0

# Loop 1: Margin Only 실험 작업 생성
for victim in "${victims[@]}"; do
    for attack in "${attacks[@]}"; do
        for fusion in "${fusions[@]}"; do
            # victim|attack|fusion|checkpoint|prefix
            task_str="${victim}|${attack}|${fusion}|${CKPT_MARGIN}|Margin"
            
            mod=$((count % 4))
            if [ $mod -eq 0 ]; then tasks_0+=("$task_str"); fi
            if [ $mod -eq 1 ]; then tasks_1+=("$task_str"); fi
            if [ $mod -eq 2 ]; then tasks_2+=("$task_str"); fi
            if [ $mod -eq 3 ]; then tasks_3+=("$task_str"); fi
            ((count++))
        done
    done
done

# Loop 2: Soft Shield Only 실험 작업 생성
for victim in "${victims[@]}"; do
    for attack in "${attacks[@]}"; do
        for fusion in "${fusions[@]}"; do
            # victim|attack|fusion|checkpoint|prefix
            task_str="${victim}|${attack}|${fusion}|${CKPT_SHIELD}|Shield"
            
            mod=$((count % 4))
            if [ $mod -eq 0 ]; then tasks_0+=("$task_str"); fi
            if [ $mod -eq 1 ]; then tasks_1+=("$task_str"); fi
            if [ $mod -eq 2 ]; then tasks_2+=("$task_str"); fi
            if [ $mod -eq 3 ]; then tasks_3+=("$task_str"); fi
            ((count++))
        done
    done
done

echo ">>> Total Tasks: $count (Expected: 510)"

# [실행]
(process_gpu_tasks 0 "${tasks_0[@]}") &
(process_gpu_tasks 1 "${tasks_1[@]}") &
(process_gpu_tasks 2 "${tasks_2[@]}") &
(process_gpu_tasks 3 "${tasks_3[@]}") &

wait
echo ">>> 🎉 All Ablation Experiments Completed!"