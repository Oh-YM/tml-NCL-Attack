#!/bin/bash

# 1. 안전한 시작
echo "🛑 Starting Extensive SOTA Evaluation..."

mkdir -p logs/extensive_eval
mkdir -p logs/extensive_eval_temp
mkdir -p logs/extensive_console_logs

# 2. 실험 설정
# ---------------------------------------------------------
# [중요] 시드가 고정된 Hybrid B 체크포인트 사용
CHECKPOINT="checkpoints/hybrid_final/Hybrid_B_L0.5_S1.0"

# 피해 모델 리스트 (timm model names)
# Transformers & Hybrids
trans_models=("pit_b_224" "cait_s24_224" "visformer_small" "deit_base_patch16_224" "tnt_s_patch16_224" "levit_256" "convit_base")
# CNNs
cnn_models=("resnet50" "densenet169" "vgg16" "vgg19" "wide_resnet101_2" "resnetv2_50x1_bit")

# 전체 피해 모델 병합
victims=("${trans_models[@]}" "${cnn_models[@]}")

# 공격 및 융합 설정
attacks=("I-FGSM" "MI-FGSM" "DI-MI-FGSM")
fusions=("SimpleAvg" "AdaEA" "SVRE" "SMER" "NAMEA")
# ---------------------------------------------------------

echo "=========================================================="
echo "🚀 Extensive Evaluation: 13 Victim Models"
echo "   - Total Experiments: 195"
echo "   - Distributed across 4 GPUs"
echo "=========================================================="

# [함수] 단일 실험 실행
run_single_eval() {
    gpu_id=$1
    victim=$2
    attack=$3
    fusion=$4
    
    exp_name="Hybrid_B"
    final_json="logs/extensive_eval/${exp_name}_${victim}_${attack}_${fusion}.json"
    console_log="logs/extensive_console_logs/${exp_name}_${victim}_${attack}_${fusion}.log"
    
    if [ -f "${final_json}" ]; then return; fi
    
    echo "[GPU ${gpu_id}] START: ${victim} | ${attack} | ${fusion}"
    
    temp_dir="logs/extensive_eval_temp/${exp_name}_${victim}_${attack}_${fusion}"
    
    # 메모리 절약을 위해 Batch Size 16 유지 (TNT, CaiT 등은 무거울 수 있음)
    CUDA_VISIBLE_DEVICES=${gpu_id} python -u main.py \
        --gpu_id ${gpu_id} \
        --victim ${victim} \
        --attack_method ${attack} \
        --fusion_strategy ${fusion} \
        --model_type tuning \
        --checkpoint_dir "${CHECKPOINT}" \
        --batch_size 32 \
        --max_samples 1000 \
        --save_dir "${temp_dir}" \
        > "${console_log}" 2>&1
        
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

# [스케줄링]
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
echo ">>> 🎉 All Extensive Evaluations Completed!"