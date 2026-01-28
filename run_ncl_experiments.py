import multiprocessing
import subprocess
import os

# --- Configurations ---
GPU_IDS = [0, 1, 2, 3]  # 사용 가능한 GPU
MAX_SAMPLES = 1000      # 전체 데이터셋 (NIPS 1000장)
BATCH_SIZE = 16         # 메모리 안전을 위해 16 설정

# Victim Models (Transfer Targets)
# 아까 Audit 코드와 동일한 구성 (CNN 2개, ViT 2개)
VICTIMS = {
    'ResNet-152': 'resnet152',
    'DenseNet-201': 'densenet201',
    'ViT-B': 'vit_base_patch16_224',
    'Swin-B': 'swin_base_patch4_window7_224',
}

# --- Experiment List Generator ---
def get_tasks():
    tasks = []
    
    # [Attack Method, Fusion Strategy] 조합 정의
    
    # 1. SVRE (Attack 내부 로직 사용, Fusion은 Dummy)
    tasks.append(('SVRE', 'SimpleAvg'))
    
    # 2. SMER (Attack 내부 로직 사용)
    tasks.append(('SMER', 'SimpleAvg'))
    
    # 3. MI-CWA (Attack 내부 로직 사용)
    tasks.append(('MI-CWA', 'SimpleAvg'))
    
    # 4. AdaEA (Base Attack: MI-FGSM + Fusion: AdaEA)
    tasks.append(('MI-FGSM', 'AdaEA'))
    
    # 5. G-CRA (Base Attack: MI-FGSM + Fusion: G-CRA) [Ours]
    tasks.append(('MI-FGSM', 'G-CRA'))

    # 실험 큐 생성 (중복 실행 방지 포함)
    final_tasks = []
    
    for v_name, v_model in VICTIMS.items():
        for attack, fusion in tasks:
            # 결과 저장 경로 (logs/ncl_results/모델명/공격_퓨전.json)
            result_dir = os.path.join("logs/ncl_results", v_model)
            result_path = os.path.join(result_dir, f"{attack}_{fusion}.json")
            
            # 결과 파일이 없으면 작업 추가
            if not os.path.exists(result_path):
                final_tasks.append((v_model, attack, fusion))
            
    return final_tasks

# --- Worker Process ---
def worker(gpu_id, task_queue):
    print(f"Helper: GPU {gpu_id} ready.")
    
    # 콘솔 로그 저장 폴더
    log_dir = "logs/console_logs_ncl"
    os.makedirs(log_dir, exist_ok=True)
    
    while not task_queue.empty():
        try:
            # 큐에서 작업 하나 꺼내기
            victim, attack, fusion = task_queue.get(timeout=3)
        except:
            break
            
        print(f"🚀 [GPU {gpu_id}] Start: {victim} | {attack} + {fusion}")
        
        # 로그 파일 열기
        log_file_path = os.path.join(log_dir, f"{victim}_{attack}_{fusion}.log")
        
        # 실행 명령어 구성
        # main.py가 GCRA 폴더에 있고, NCL 모델을 로드하도록 설정되어 있어야 합니다.
        cmd = [
            "python", "-u", "main.py",
            "--gpu_id", str(gpu_id),
            "--victim", victim,
            "--attack_method", attack,
            "--fusion_strategy", fusion,
            "--batch_size", str(BATCH_SIZE),
            "--max_samples", str(MAX_SAMPLES),
            "--save_dir", "logs/ncl_results"  # 결과 저장 위치
        ]
        
        with open(log_file_path, "w") as f:
            try:
                # main.py 실행
                subprocess.run(cmd, stdout=f, stderr=f, check=True)
                print(f"✅ [GPU {gpu_id}] Done: {victim} | {attack} + {fusion}")
            except subprocess.CalledProcessError:
                print(f"❌ [GPU {gpu_id}] Fail: {victim} | {attack} + {fusion} (See logs)")
        
    print(f"Helper: GPU {gpu_id} retired.")

if __name__ == "__main__":
    # 필요한 폴더 생성
    os.makedirs("logs/ncl_results", exist_ok=True)
    os.makedirs("logs/console_logs_ncl", exist_ok=True)
    
    tasks = get_tasks()
    queue = multiprocessing.Queue()
    
    print(f"=== NCL Input Grad Attack Experiment ===")
    print(f"Total Tasks: {len(tasks)}")
    print(f"Victim Models: {list(VICTIMS.keys())}")
    
    # 작업 큐 채우기
    for t in tasks:
        queue.put(t)
        
    # GPU별 워커 프로세스 시작
    processes = []
    for gpu_id in GPU_IDS:
        p = multiprocessing.Process(target=worker, args=(gpu_id, queue))
        p.start()
        processes.append(p)
        
    # 모든 작업 완료 대기
    for p in processes:
        p.join()
        
    print("All NCL experiments completed!")