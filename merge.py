import os
import json
import pandas as pd
import glob

# ==========================================================
#  [설정] 경로 및 논문용 표기 기준 정의
# ==========================================================
LOG_ROOT = "logs/final_results" 
OUTPUT_DIR = "paper_tables"

# 1. Victim 모델 그룹 (ViT vs CNN)
VITS = ["ViT-B", "PiT-B", "CaiT-S", "ViS", "DeiT-B", "TNT-S", "LeViT", "ConV", "Swin-B"]
CNNS = ["RN50", "RN152", "DN201", "DN169", "VGG16", "VGG19", "WRN101", "BiT50"]

# 2. 행(Row) 정렬 순서
BASE_ORDER = ["I-FGSM", "MI-FGSM", "DI-MI-FGSM"]
FUSION_ORDER = ["Ens", "AdaEA", "SVRE", "SMER", "NAMEA"] 

# 3. 이름 매핑 (코드용 이름 -> 표기용 이름)
FUSION_MAP = {
    "SimpleAvg": "Ens", 
    "AdaEA": "AdaEA",
    "SVRE": "SVRE",
    "SMER": "SMER",
    "NAMEA": "NAMEA",
    "MICWA": "CWA"
}

def main():
    if not os.path.exists(LOG_ROOT):
        print(f"❌ Error: '{LOG_ROOT}' 폴더가 없습니다. 평가가 완료되었는지 확인하세요.")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # '_logs'로 끝나는 껍데기(터미널 로그) 폴더는 무시하고, 진짜 JSON이 있는 폴더만 순회
    subfolders = [f.path for f in os.scandir(LOG_ROOT) if f.is_dir() and not f.name.endswith('_logs')]
    
    print(f"🔍 Found {len(subfolders)} valid evaluation folders. Generating tables...\n")

    for folder in subfolders:
        folder_name = os.path.basename(folder)
        
        # JSON 파일 목록 수집
        json_files = glob.glob(os.path.join(folder, "*.json"))
        data_list = []

        for json_path in json_files:
            try:
                with open(json_path, 'r') as f:
                    data = json.load(f)
                    
                    victim = data.get('victim')
                    raw_fusion = data.get('fusion')
                    base = data.get('attack')
                    asr = data.get('asr', 0.0)
                    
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
            continue

        print(f"📂 Processing: {folder_name} ({len(data_list)} results found)")

        df = pd.DataFrame(data_list)
        pivot = df.pivot_table(index=['Base', 'Fusion'], columns='Victim', values='ASR')

        # 존재하는 컬럼만 필터링
        existing_vits = [v for v in VITS if v in pivot.columns]
        existing_cnns = [c for c in CNNS if c in pivot.columns]

        # 평균(Avg) 계산
        if existing_vits:
            pivot['ViT Avg'] = pivot[existing_vits].mean(axis=1)
        if existing_cnns:
            pivot['CNN Avg'] = pivot[existing_cnns].mean(axis=1)

        # 열(Column) 순서 재배치 (ViTs -> ViT Avg -> CNNs -> CNN Avg)
        final_cols = existing_vits + ['ViT Avg'] + existing_cnns + ['CNN Avg']
        final_cols = [col for col in final_cols if col in pivot.columns or col.endswith('Avg')]
        pivot = pivot.reindex(columns=final_cols)

        # 행(Row) 정렬 로직 적용
        pivot = pivot.reset_index()
        pivot['_base_rank'] = pivot['Base'].apply(lambda x: BASE_ORDER.index(x) if x in BASE_ORDER else 99)
        pivot['_fusion_rank'] = pivot['Fusion'].apply(lambda x: FUSION_ORDER.index(x) if x in FUSION_ORDER else 99)
        
        pivot = pivot.sort_values(by=['_base_rank', '_fusion_rank'])
        pivot = pivot.drop(columns=['_base_rank', '_fusion_rank'])
        pivot = pivot.set_index(['Base', 'Fusion'])

        # CSV 파일로 저장
        output_path = os.path.join(OUTPUT_DIR, f"Table_{folder_name}.csv")
        pivot.to_csv(output_path, float_format="%.1f")
        print(f"   ✅ Saved: {output_path}")

    print("\n🎉 All tables successfully generated in 'paper_tables/' directory.")

if __name__ == "__main__":
    main()