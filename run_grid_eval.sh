#!/bin/bash

# 로그 저장소
mkdir -p logs/tuning_eval

# 평가할 융합 전략 리스트
fusions=("SimpleAvg" "AdaEA" "SVRE" "SMER" "NAMEA")
# 공격 대상 (표준)
victim="ResNet-152"
# 공격 기법 (가장 강력한 DI-MI-FGSM 사용 -> 변별력 확보)
attack="DI-MI-FGSM"

echo "=========================================================="
echo "🚀 Grid Evaluation Start: 18 Configs x 5 Fusions = 90 Jobs"
echo "   Target: ${victim} | Attack: ${attack}"
echo "=========================================================="

# 튜닝된 모델 폴더 리스트업
exp_dirs=($(ls -d checkpoints/tuning/*))
num_exps=${#exp_dirs[@]}
echo ">>> Found ${num_exps} configurations."

# GPU별로 작업 할당 함수
run_gpu_jobs() {
    gpu_id=$1
    shift
    assigned_dirs=("$@")
    
    for dir_path in "${assigned_dirs[@]}"; do
        exp_name=$(basename "${dir_path}")
        
        for fusion in "${fusions[@]}"; do
            log_file="logs/tuning_eval/${exp_name}_${fusion}.json"
            
            # 이미 결과가 있으면 스킵
            if [ -f "${log_file}" ]; then
                echo "[GPU ${gpu_id}] Skip ${exp_name} + ${fusion} (Already done)"
                continue
            fi
            
            echo "[GPU ${gpu_id}] Eval: ${exp_name} + ${fusion}"
            
            # main.py 실행 (model_type=tuning)
            CUDA_VISIBLE_DEVICES=${gpu_id} python -u main.py \
                --gpu_id ${gpu_id} \
                --victim ${victim} \
                --attack_method ${attack} \
                --fusion_strategy ${fusion} \
                --model_type tuning \
                --checkpoint_dir "${dir_path}" \
                --batch_size 16 \
                --max_samples 1000 \
                --save_dir "logs/tuning_eval_temp" > /dev/null 2>&1
            
            # 결과 JSON을 보기 좋게 이동/이름변경
            # main.py는 logs/tuning_eval_temp/ResNet-152/DI-MI-FGSM_Fusion.json 에 저장함
            # 이를 logs/tuning_eval/{exp_name}_{fusion}.json 으로 이동
            src_json="logs/tuning_eval_temp/${victim}/${attack}_${fusion}.json"
            if [ -f "${src_json}" ]; then
                mv "${src_json}" "${log_file}"
                # 결과 파일 안에 exp_name 정보를 심어주면 좋지만, 파일명으로 식별 가능
            fi
        done
    done
}

# 작업 분배 (Round Robin)
gpu0_dirs=()
gpu1_dirs=()
gpu2_dirs=()
gpu3_dirs=()

count=0
for dir in "${exp_dirs[@]}"; do
    mod=$((count % 4))
    if [ $mod -eq 0 ]; then gpu0_dirs+=("$dir"); fi
    if [ $mod -eq 1 ]; then gpu1_dirs+=("$dir"); fi
    if [ $mod -eq 2 ]; then gpu2_dirs+=("$dir"); fi
    if [ $mod -eq 3 ]; then gpu3_dirs+=("$dir"); fi
    ((count++))
done

# 병렬 실행
(run_gpu_jobs 0 "${gpu0_dirs[@]}") &
(run_gpu_jobs 1 "${gpu1_dirs[@]}") &
(run_gpu_jobs 2 "${gpu2_dirs[@]}") &
(run_gpu_jobs 3 "${gpu3_dirs[@]}") &

wait
echo ">>> All evaluations completed!"