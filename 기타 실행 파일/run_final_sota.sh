#!/bin/bash

# [수정됨] 스크립트 내부에서 pkill을 하면 자기 자신이 죽으므로 삭제했습니다.
# 만약 기존 프로세스를 정리하고 싶다면, 이 스크립트를 실행하기 전에
# 터미널에 'pkill -u tmluser -f python'을 직접 입력하세요.

echo "🛑 Starting SOTA Evaluation..."

# 1. 로그 폴더 생성
mkdir -p logs/sota_eval
mkdir -p logs/sota_eval_temp
mkdir -p logs/sota_console_logs

# 2. 실험 설정
# ---------------------------------------------------------
# 체크포인트 경로 (Hybrid B)
CHECKPOINT="checkpoints/hybrid_final/Hybrid_B_L0.5_S1.0"

# 피해 모델 (4개)
victims=("DenseNet-201" "ViT-B" "Swin-B" "ResNet-152")

# 공격 기법 (3개)
attacks=("I-FGSM" "MI-FGSM" "DI-MI-FGSM")

# 융합 전략 (5개)
fusions=("SimpleAvg" "AdaEA" "SVRE" "SMER" "NAMEA")
# ---------------------------------------------------------

echo "=========================================================="
echo "🚀 Hybrid B (SOTA) Final Evaluation"
echo "   - Model: Hybrid_B_L0.5_S1.0"
echo "   - Total Jobs: 60 (distributed over 4 GPUs)"
echo "   - Parallelism: 2 jobs/GPU (Batch Size 16)"
echo "=========================================================="

# [함수] 단일 실험 실행
run_single_eval() {
    gpu_id=$1
    victim=$2
    attack=$3
    fusion=$4
    
    # 로그 파일명 정의
    exp_name="Hybrid_B"
    final_json="logs/sota_eval/${exp_name}_${victim}_${attack}_${fusion}.json"
    console_log="logs/sota_console_logs/${exp_name}_${victim}_${attack}_${fusion}.log"
    
    # 이미 완료된 실험은 스킵
    if [ -f "${final_json}" ]; then
        echo "[GPU ${gpu_id}] SKIP: ${victim} | ${attack} | ${fusion}"
        return
    fi
    
    echo "[GPU ${gpu_id}] START: ${victim} | ${attack} | ${fusion}"
    
    # 임시 저장 폴더
    temp_dir="logs/sota_eval_temp/${exp_name}_${victim}_${attack}_${fusion}"
    
    # main.py 실행 (Batch Size 16으로 안전하게)
    # [주의] 여기서 오류가 나도 다음으로 넘어가도록 || true 추가
    CUDA_VISIBLE_DEVICES=${gpu_id} python -u main.py \
        --gpu_id ${gpu_id} \
        --victim ${victim} \
        --attack_method ${attack} \
        --fusion_strategy ${fusion} \
        --model_type tuning \
        --checkpoint_dir "${CHECKPOINT}" \
        --batch_size 16 \
        --max_samples 1000 \
        --save_dir "${temp_dir}" \
        > "${console_log}" 2>&1
        
    # 결과 파일 이동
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

# [스케줄링] 작업 분배 (Round Robin)
echo ">>> Distributing tasks..."

tasks_0=()
tasks_1=()
tasks_2=()
tasks_3=()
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
echo ">>> 🎉 All SOTA evaluations completed!"