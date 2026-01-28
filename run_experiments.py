import multiprocessing
import subprocess
import time
import os

# --- Configurations ---
GPU_IDS = [0, 1, 2, 3]  # 사용 가능한 GPU ID 리스트
MAX_SAMPLES = 1000       # 실험당 샘플 수 (빠른 확인을 위해 조정 가능)

# Victim Models (User Name : Timm/Torchvision Name)
VICTIMS = {
    'ResNet-50': 'resnet50',
    'ViT-B': 'vit_base_patch16_224',
    'Swin-B': 'swin_base_patch4_window7_224',
    'DeiT-B': 'deit_base_patch16_224',
    'WRN101-2': 'wide_resnet101_2',
    'Swin-T': 'swin_tiny_patch4_window7_224',
    'BiT-50': 'resnetv2_50x1_bitm',
    'BiT-101': 'resnetv2_101x1_bitm',
}

# --- Experiment List Generator ---
def get_tasks():
    tasks = []
    for v_name, v_model in VICTIMS.items():
        # 1. Baselines
        tasks.append((v_model, 'MI-FGSM', 'SimpleAvg'))
        tasks.append((v_model, 'MI-FGSM', 'AdaEA'))
        
        # 2. Competitors
        tasks.append((v_model, 'CWA', 'SimpleAvg')) 
        tasks.append((v_model, 'SMER', 'SimpleAvg'))
        
        # 3. Ours Main
        tasks.append((v_model, 'MI-FGSM', 'G-CRA'))
        
        # 4. Ours Optimization
        for opt in ['PGN', 'NCS', 'GRA']:
            tasks.append((v_model, opt, 'G-CRA'))

        # 5. Ours Input Diversity
        for inp in ['L2T', 'BSR', 'OPS']:
            tasks.append((v_model, inp, 'G-CRA'))
            tasks.append((v_model, inp, 'SimpleAvg')) 

    # 이미 완료된 실험은 건너뛰기 (중복 방지)
    final_tasks = []
    for t in tasks:
        victim, attack, fusion = t
        result_path = f"logs/final_results/{victim}/{attack}_{fusion}.json"
        if not os.path.exists(result_path):
            final_tasks.append(t)
            
    return final_tasks

# --- Worker Process ---
def worker(gpu_id, task_queue):
    print(f"Helper: GPU {gpu_id} started.")
    
    console_log_dir = "logs/console_logs"
    os.makedirs(console_log_dir, exist_ok=True)
    
    while not task_queue.empty():
        try:
            victim, attack, fusion = task_queue.get(timeout=3)
        except:
            break
            
        print(f"🚀 GPU {gpu_id} starting: {victim} / {attack} / {fusion}")
        
        log_file_path = os.path.join(console_log_dir, f"run_{victim}_{attack}_{fusion}.log")
        log_file = open(log_file_path, "w")
        
        cmd = [
            "python", "-u", "main.py",
            "--gpu_id", str(gpu_id),
            "--victim", victim,
            "--attack_method", attack,
            "--fusion_strategy", fusion,
            "--batch_size", "8"
            "--max_samples", str(MAX_SAMPLES)
        ]
        
        try:
            subprocess.run(cmd, stdout=log_file, stderr=log_file, check=True)
        except subprocess.CalledProcessError:
            print(f"❌ Error on GPU {gpu_id}: {victim} / {attack} / {fusion}")
        
        log_file.close()
        
    print(f"Helper: GPU {gpu_id} finished work.")

if __name__ == "__main__":
    # 폴더 구조 미리 생성
    os.makedirs("logs/final_results", exist_ok=True)
    os.makedirs("logs/console_logs", exist_ok=True)
    
    tasks = get_tasks()
    queue = multiprocessing.Queue()
    
    print(f"Total Experiments Remaining: {len(tasks)}")
    for t in tasks:
        queue.put(t)
        
    processes = []
    for gpu_id in GPU_IDS:
        p = multiprocessing.Process(target=worker, args=(gpu_id, queue))
        p.start()
        processes.append(p)
        
    for p in processes:
        p.join()
        
    print("All experiments completed!")