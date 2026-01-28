import os
import json
import glob
import pandas as pd

def merge_pgd_results():
    # run_experiment.py에서 결과가 저장되는 경로
    base_dir = "logs/final_exp"
    
    # 파일명 패턴이 {Victim}_PGD.json 인 것들만 찾음
    files = glob.glob(os.path.join(base_dir, "*_PGD.json"))

    if not files:
        print(f"❌ '{base_dir}' 폴더에서 PGD 결과 파일(*_PGD.json)을 찾을 수 없습니다.")
        print("   아직 실험이 끝나지 않았거나, 경로가 잘못되었을 수 있습니다.")
        return

    results = {}

    print(f"📂 Found {len(files)} result files. Merging...")

    for f_path in files:
        filename = os.path.basename(f_path)
        # 파일명에서 Victim 모델 이름 추출 (예: ResNet-50_PGD.json -> ResNet-50)
        victim_name = filename.replace("_PGD.json", "")

        try:
            with open(f_path, 'r') as f:
                data = json.load(f)
                # data 구조: {'NCL_WA-S-SVRE': 55.2, 'EAT_SimpleAvg': 10.5, ...}
                
                for method_name, asr in data.items():
                    if method_name not in results:
                        results[method_name] = {}
                    results[method_name][victim_name] = asr
        except Exception as e:
            print(f"⚠️ Error reading {filename}: {e}")

    # 데이터프레임 생성 (행: 공격방법, 열: 타겟모델)
    if not results:
        print("❌ 데이터가 비어있습니다.")
        return

    df = pd.DataFrame(results).T 
    
    # 모델 이름(컬럼) 알파벳순 정렬
    cols = list(df.columns)
    cols.sort()
    df = df[cols]

    # 평균(Avg) 점수 계산 및 추가
    df['Avg'] = df.mean(axis=1)

    # 평균 점수가 높은 순서대로 정렬 (1등이 맨 위로)
    df = df.sort_values(by='Avg', ascending=False)

    # 콘솔 출력
    print("\n" + "="*60)
    print(" 🏆 PGD Attack Benchmark Results (Standard Victims)")
    print("="*60)
    print(df)
    print("="*60)

    # CSV 파일로 저장
    save_name = "final_pgd_results.csv"
    df.to_csv(save_name)
    print(f"\n✅ Successfully saved results to '{save_name}'")

if __name__ == "__main__":
    merge_pgd_results()