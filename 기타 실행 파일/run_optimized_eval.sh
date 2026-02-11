#!/bin/bash

echo "🛑 Starting SOTA Evaluation (Verification Mode)..."

# 1. 로그 폴더 생성 (이름 통일)
mkdir -p logs/확인용
mkdir -p logs/확인용_temp
mkdir -p logs/확인용_console_logs

# 2. 실험 설정
CHECKPOINT="checkpoints/hybrid_final/Hybrid_B_L0.5_S1.0"
victims=("DenseNet-201" "ViT-B")
attacks=("I-FGSM" "MI-FGSM" "DI-MI-FGSM")
fusions=("SimpleAvg" "AdaEA" "SVRE" "SMER" "NAMEA")

echo "=========================================================="
echo "🚀 Hybrid B Verification"
echo "   - Model: Hybrid_B_L0.5_S1.0"
echo "   - Parallelism: 2 jobs/GPU (Batch Size 16)"
echo "=========================================================="

# [함수] 단일 실험 실행
run_single_eval() {
    gpu_id=$1
    victim=$2
    attack=$3
    fusion=$4
    
    exp_name="Hybrid_B"
    final_json="logs/확인용/${exp_name}_${victim}_${attack}_${fusion}.json"
    console_log="logs/확인용_console_logs/${exp_name}_${victim}_${attack}_${fusion}.log"
    
    # [수정 1] 경로 이름을 mkdir한 곳과 똑같이 맞춤 (확인용_temp)
    temp_dir="logs/확인용_temp/${exp_name}_${victim}_${attack}_${fusion}"
    
    if [ -f "${final_json}" ]; then
        echo "[GPU ${gpu_id}] SKIP: ${victim} | ${attack} | ${fusion}"
        return
    fi
    
    echo "[GPU ${gpu_id}] START: ${victim} | ${attack} | ${fusion}"
    
    # [수정 2] --gpu_id 0 으로 고정 (CUDA_VISIBLE_DEVICES가 물리 GPU를 격리하므로)
    # [수정 3] --batch_size 16 으로 변경 (안전성 확보)
    CUDA_VISIBLE_DEVICES=${gpu_id} python -u main.py \
        --gpu_id 0 \
        --victim "${victim}" \
        --attack_method "${attack}" \
        --fusion_strategy "${fusion}" \
        --model_type tuning \
        --checkpoint_dir "${CHECKPOINT}" \
        --batch_size 16 \
        --max_samples 1000 \
        --save_dir "${temp_dir}" \
        > "${console_log}" 2>&1
        
    src_json="${temp_dir}/${victim}/${attack}_${fusion}.json"
    if [ -f "${src_json}" ]; then
        mv "${src_json}" "${final_json}"
        rm -rf "${temp_dir}"
    fi
}

# [함수] GPU별 작업 처리 (2-Parallel)
process_gpu_tasks() {
    gpu_id=$1
    shift
    tasks=("$@")
    total=${#tasks[@]}
    
    for ((i=0; i<total; i+=2)); do
        task1="${tasks[i]}"
        task2="${tasks[i+1]}"
        
        if [ -n "$task1" ]; then
            IFS=':' read -r v a f <<< "$task1"
            run_single_eval $gpu_id "$v" "$a" "$f" &
        fi
        
        if [ -n "$task2" ]; then
            IFS=':' read -r v a f <<< "$task2"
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
            task_str="${victim}:${attack}:${fusion}"
            mod=$((count % 4))
            if [ $mod -eq 0 ]; then tasks_0+=("$task_str"); fi
            if [ $mod -eq 1 ]; then tasks_1+=("$task_str"); fi
            if [ $mod -eq 2 ]; then tasks_2+=("$task_str"); fi
            if [ $mod -eq 3 ]; then tasks_3+=("$task_str"); fi
            ((count++))
        done
    done
done

echo ">>> Total Tasks: $count"

# [실행]
(process_gpu_tasks 0 "${tasks_0[@]}") &
(process_gpu_tasks 1 "${tasks_1[@]}") &
(process_gpu_tasks 2 "${tasks_2[@]}") &
(process_gpu_tasks 3 "${tasks_3[@]}") &

wait
echo ">>> 🎉 All verification evaluations completed!"