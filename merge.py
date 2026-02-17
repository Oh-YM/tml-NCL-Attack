import os
import json
import pandas as pd
import glob

# ==========================================================
#  [설정] 모델 및 공격 순서 정의
# ==========================================================
#LOG_ROOT = "logs/final_results"
LOG_ROOT = "logs/final_results_fair"
OUTPUT_DIR = "paper_tables"

# 1. Victim 모델 그룹 (ViT vs CNN)
VITS = ["ViT-B", "PiT-B", "CaiT-S", "ViS", "DeiT-B", "TNT-S", "LeViT", "ConV", "Swin-B"]
CNNS = ["RN50", "RN152", "DN201", "DN169", "VGG16", "VGG19", "WRN101", "BiT50"]

# 2. 행(Row) 정렬 순서
BASE_ORDER = ["I-FGSM", "MI-FGSM", "DI-MI-FGSM"]
FUSION_ORDER = ["Ens", "AdaEA", "SVRE", "SMER", "NAMEA"] # 표에 표시될 이름 기준

# 3. 이름 매핑 (코드용 이름 -> 표기용 이름)
FUSION_MAP = {
    "SimpleAvg": "Ens",   # SimpleAvg를 표에서는 Ens로 표기
    "AdaEA": "AdaEA",
    "SVRE": "SVRE",
    "SMER": "SMER",
    "NAMEA": "NAMEA",
    "MICWA": "CWA"
}

def main():
    if not os.path.exists(LOG_ROOT):
        print(f"❌ Error: '{LOG_ROOT}' 폴더가 없습니다.")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # NCL 체크포인트 폴더별로 순회
    subfolders = [f.path for f in os.scandir(LOG_ROOT) if f.is_dir()]
    
    print(f"🔍 Found {len(subfolders)} checkpoints. Generating tables...\n")

    for folder in subfolders:
        folder_name = os.path.basename(folder) # 예: hybrid_L0.5...
        print(f"📂 Processing: {folder_name}")
        
        # JSON 파일 읽기
        json_files = glob.glob(os.path.join(folder, "*.json"))
        data_list = []

        for json_path in json_files:
            try:
                with open(json_path, 'r') as f:
                    data = json.load(f)
                    
                    # 데이터 추출
                    victim = data.get('victim')
                    raw_fusion = data.get('fusion')
                    base = data.get('attack')
                    asr = data.get('asr', 0.0)
                    
                    # 표기용 이름으로 변환
                    fusion_display = FUSION_MAP.get(raw_fusion, raw_fusion)

                    data_list.append({
                        'Base': base,
                        'Fusion': fusion_display,
                        'Victim': victim,
                        'ASR': asr
                    })
            except Exception as e:
                pass

        if not data_list:
            print("   -> No data found.")
            continue

        # 1. DataFrame 생성
        df = pd.DataFrame(data_list)

        # 2. 피벗 테이블 생성 (Index: Base+Fusion, Col: Victim)
        pivot = df.pivot_table(index=['Base', 'Fusion'], columns='Victim', values='ASR')

        # 3. 누락된 모델이 있을 경우 NaN 방지 (0.0 처리 혹은 무시)
        # 존재하는 컬럼만 선택하여 평균 계산
        existing_vits = [v for v in VITS if v in pivot.columns]
        existing_cnns = [c for c in CNNS if c in pivot.columns]

        # 4. 평균 컬럼 계산 (ViT Avg, CNN Avg)
        if existing_vits:
            pivot['ViT Avg'] = pivot[existing_vits].mean(axis=1)
        if existing_cnns:
            pivot['CNN Avg'] = pivot[existing_cnns].mean(axis=1)

        # 5. 컬럼 정렬 (ViTs -> ViT Avg -> CNNs -> CNN Avg)
        final_cols = existing_vits + ['ViT Avg'] + existing_cnns + ['CNN Avg']
        pivot = pivot.reindex(columns=final_cols)

        # 6. 행(Row) 정렬 (Base Order -> Fusion Order)
        # MultiIndex 정렬을 위해 사용자 정의 순서 적용
        pivot = pivot.reset_index()
        pivot['_base_rank'] = pivot['Base'].apply(lambda x: BASE_ORDER.index(x) if x in BASE_ORDER else 99)
        pivot['_fusion_rank'] = pivot['Fusion'].apply(lambda x: FUSION_ORDER.index(x) if x in FUSION_ORDER else 99)
        
        pivot = pivot.sort_values(by=['_base_rank', '_fusion_rank'])
        
        # 정렬용 임시 컬럼 삭제 및 인덱스 재설정
        pivot = pivot.drop(columns=['_base_rank', '_fusion_rank'])
        pivot = pivot.set_index(['Base', 'Fusion'])

        # 7. CSV 저장 (소수점 1자리 포맷팅)
        output_path = os.path.join(OUTPUT_DIR, f"Table_{folder_name}.csv")
        pivot.to_csv(output_path, float_format="%.1f")
        print(f"   ✅ Saved: {output_path}")

    print("\n🎉 All tables generated in 'paper_tables/' directory.")

if __name__ == "__main__":
    main()