#!/bin/bash

# 1. 안전한 시작 및 로그 폴더 생성
echo "🛑 Starting Final Extensive Evaluation (510 Experiments)..."

# [요청하신 경로 설정]
LOG_DIR="logs/최종"
TEMP_DIR="logs/최종_temp"
CONSOLE_DIR="logs/최종_console_log"

mkdir -p "${LOG_DIR}"
mkdir -p "${TEMP_DIR}"
mkdir -p "${CONSOLE_DIR}"

# 2. 실험 설정
# ---------------------------------------------------------
# [1] Surrogate Models 설정 (2가지)
# (1) Hybrid NCL (체크포인트 경로)
HYBRID_CKPT="checkpoints/hybrid_final/Hybrid_B_L0.5_S1.0"
# (2) Standard (경로 없음, 빈 문자열)
STANDARD_CKPT="" 

# [2] Victim Models (17개) - main.py의 victim_map 키와 일치해야 함
# ViTs & Hybrids
trans_victims=("ViT-B" "PiT-B" "CaiT-S" "ViS" "DeiT-B" "TNT-S" "LeViT" "ConV" "Swin-B")
# CNNs
cnn_victims=("RN50" "RN152" "DN201" "DN169" "VGG16" "VGG19" "WRN101" "BiT50")

# 전체 합치기
victims=("${trans_victims[@]}" "${cnn_victims[@]}")

# [3] Attacks & Fusions
attacks=("I-FGSM" "MI-FGSM" "DI-MI-FGSM")
fusions=("SimpleAvg" "AdaEA" "SVRE" "SMER" "NAMEA")
# ---------------------------------------------------------

echo "=========================================================="
echo "🚀 Final Evaluation Setup"
echo "   - Victim Models: 17 types"
echo "   - Surrogate Types: Hybrid NCL vs Standard"
echo "   - Total Experiments: 510 (2 types * 5 fusions * 3 attacks * 17 victims)"
echo "   - GPU Distribution: 4 GPUs"
echo "=========================================================="

# [함수] 단일 실험 실행
run_single_eval() {
    gpu_id=$1
    victim=$2
    attack=$3
    fusion=$4
    model_type=$5
    ckpt_path=$6
    
    # 로그 파일명 (구분을 위해 model_type 포함)
    # 예: Hybrid_B_ViT-B_NAMEA.json 또는 Standard_ViT-B_NAMEA.json
    if [ "$model_type" == "tuning" ]; then
        prefix="Hybrid_B"
    else
        prefix="Standard"
    fi
    
    final_json="${LOG_DIR}/${prefix}_${victim}_${attack}_${fusion}.json"
    console_log="${CONSOLE_DIR}/${prefix}_${victim}_${attack}_${fusion}.log"
    
    # 이미 완료된 실험은 스킵
    if [ -f "${final_json}" ]; then return; fi
    
    echo "[GPU ${gpu_id}] START: ${prefix} | ${victim} | ${attack} | ${fusion}"
    
    temp_dir="${TEMP_DIR}/${prefix}_${victim}_${attack}_${fusion}"
    
    # Checkpoint 인자 처리
    if [ -z "$ckpt_path" ]; then
        ckpt_arg=""
    else
        ckpt_arg="--checkpoint_dir ${ckpt_path}"
    fi
    
    # main.py 실행
    # Standard 모델일 경우 checkpoint_dir 없이 실행
    CUDA_VISIBLE_DEVICES=${gpu_id} python -u main.py \
        --gpu_id ${gpu_id} \
        --victim ${victim} \
        --attack_method ${attack} \
        --fusion_strategy ${fusion} \
        --model_type ${model_type} \
        ${ckpt_arg} \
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
    
    # 2개씩 병렬 실행 (Batch 32 기준 VRAM 여유 있을 시)
    # VRAM이 부족하면 i+=1로 변경하고 task2 관련 코드 주석 처리하세요.
    for ((i=0; i<total; i+=2)); do
        task1="${tasks[i]}"
        task2="${tasks[i+1]}"
        
        # 구분자 '|'로 분리
        if [ -n "$task1" ]; then
            IFS='|' read -r v a f m c <<< "$task1"
            run_single_eval $gpu_id "$v" "$a" "$f" "$m" "$c" &
        fi
        
        if [ -n "$task2" ]; then
            IFS='|' read -r v a f m c <<< "$task2"
            run_single_eval $gpu_id "$v" "$a" "$f" "$m" "$c" &
        fi
        
        wait
    done
}

# [스케줄링] 작업 분배
echo ">>> Distributing tasks..."
tasks_0=(); tasks_1=(); tasks_2=(); tasks_3=()
count=0

# 1. Hybrid NCL 실험 작업 생성
for victim in "${victims[@]}"; do
    for attack in "${attacks[@]}"; do
        for fusion in "${fusions[@]}"; do
            # victim:attack:fusion:model_type:checkpoint
            task_str="${victim}|${attack}|${fusion}|tuning|${HYBRID_CKPT}"
            
            mod=$((count % 4))
            if [ $mod -eq 0 ]; then tasks_0+=("$task_str"); fi
            if [ $mod -eq 1 ]; then tasks_1+=("$task_str"); fi
            if [ $mod -eq 2 ]; then tasks_2+=("$task_str"); fi
            if [ $mod -eq 3 ]; then tasks_3+=("$task_str"); fi
            ((count++))
        done
    done
done

# 2. Standard 실험 작업 생성
for victim in "${victims[@]}"; do
    for attack in "${attacks[@]}"; do
        for fusion in "${fusions[@]}"; do
            # victim:attack:fusion:model_type:checkpoint(Empty)
            task_str="${victim}|${attack}|${fusion}|standard|"
            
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
echo ">>> 🎉 All Final Experiments Completed!"