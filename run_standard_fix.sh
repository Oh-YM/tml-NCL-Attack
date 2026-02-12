#!/bin/bash

# 1. 안전한 시작 및 로그 폴더 생성
echo "🛑 Starting Standard Model Re-evaluation (Fixed ViT)..."

# [중요] 기존 이미지 폴더 처리
# 기존에 잘못된 모델로 생성된 이미지가 있으면 백업(이름 변경) 처리하여
# main.py가 강제로 이미지를 새로 생성하도록 유도합니다.
IMG_DIR="adv_images/standard_standard"
if [ -d "$IMG_DIR" ]; then
    BACKUP_NAME="${IMG_DIR}_old_$(date +%Y%m%d_%H%M%S)"
    echo "⚠️  Existing images found in '$IMG_DIR'."
    echo "    Renaming to '$BACKUP_NAME' to force regeneration..."
    mv "$IMG_DIR" "$BACKUP_NAME"
fi

# [Standard 재실험 전용 로그 경로]
LOG_DIR="logs/standard_fix"
TEMP_DIR="logs/standard_fix_temp"
CONSOLE_DIR="logs/standard_fix_console"

mkdir -p "${LOG_DIR}"
mkdir -p "${TEMP_DIR}"
mkdir -p "${CONSOLE_DIR}"

# 2. 실험 설정
# ---------------------------------------------------------
# [1] Surrogate Type: Standard Only
MODEL_TYPE="standard"

# [2] Victim Models (17개)
trans_victims=("ViT-B" "PiT-B" "CaiT-S" "ViS" "DeiT-B" "TNT-S" "LeViT" "ConV" "Swin-B")
cnn_victims=("RN50" "RN152" "DN201" "DN169" "VGG16" "VGG19" "WRN101" "BiT50")
victims=("${trans_victims[@]}" "${cnn_victims[@]}")

# [3] Attacks & Fusions
attacks=("I-FGSM" "MI-FGSM" "DI-MI-FGSM")
fusions=("SimpleAvg" "AdaEA" "SVRE" "SMER" "NAMEA")
# ---------------------------------------------------------

echo "=========================================================="
echo "🚀 Standard Model Re-evaluation Setup"
echo "   - Target: Clean Standard Baseline (Fixed ViT-Tiny)"
echo "   - Action: Regenerate Adversarial Images & Evaluate"
echo "   - GPU Distribution: 4 GPUs"
echo "=========================================================="

# [함수] 단일 실험 실행
run_single_eval() {
    gpu_id=$1
    victim=$2
    attack=$3
    fusion=$4
    
    # 결과 파일명
    prefix="Standard"
    final_json="${LOG_DIR}/${prefix}_${victim}_${attack}_${fusion}.json"
    console_log="${CONSOLE_DIR}/${prefix}_${victim}_${attack}_${fusion}.log"
    
    # 이미 완료된 실험은 스킵
    if [ -f "${final_json}" ]; then return; fi
    
    echo "[GPU ${gpu_id}] START: ${prefix} | ${victim} | ${attack} | ${fusion}"
    
    temp_dir="${TEMP_DIR}/${prefix}_${victim}_${attack}_${fusion}"
    
    # main.py 실행
    CUDA_VISIBLE_DEVICES=${gpu_id} python -u main.py \
        --gpu_id ${gpu_id} \
        --victim ${victim} \
        --attack_method ${attack} \
        --fusion_strategy ${fusion} \
        --model_type ${MODEL_TYPE} \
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

# [함수] GPU 작업 처리기
process_gpu_tasks() {
    gpu_id=$1
    shift
    tasks=("$@")
    total=${#tasks[@]}
    
    # 2개씩 병렬 실행
    for ((i=0; i<total; i+=2)); do
        task1="${tasks[i]}"
        task2="${tasks[i+1]}"
        
        if [ -n "$task1" ]; then
            IFS='|' read -r v a f <<< "$task1"
            run_single_eval $gpu_id "$v" "$a" "$f" &
        fi
        
        if [ -n "$task2" ]; then
            IFS='|' read -r v a f <<< "$task2"
            run_single_eval $gpu_id "$v" "$a" "$f" &
        fi
        
        wait
    done
}

# [스케줄링] 작업 분배
echo ">>> Distributing tasks..."
tasks_0=(); tasks_1=(); tasks_2=(); tasks_3=()
count=0

for victim in "${victims[@]}"; do
    for attack in "${attacks[@]}"; do
        for fusion in "${fusions[@]}"; do
            task_str="${victim}|${attack}|${fusion}"
            
            mod=$((count % 4))
            if [ $mod -eq 0 ]; then tasks_0+=("$task_str"); fi
            if [ $mod -eq 1 ]; then tasks_1+=("$task_str"); fi
            if [ $mod -eq 2 ]; then tasks_2+=("$task_str"); fi
            if [ $mod -eq 3 ]; then tasks_3+=("$task_str"); fi
            ((count++))
        done
    done
done

echo ">>> Total Tasks: $count (Expected: 255)"

# [실행]
(process_gpu_tasks 0 "${tasks_0[@]}") &
(process_gpu_tasks 1 "${tasks_1[@]}") &
(process_gpu_tasks 2 "${tasks_2[@]}") &
(process_gpu_tasks 3 "${tasks_3[@]}") &

wait
echo ">>> 🎉 Standard Re-evaluation Completed!"