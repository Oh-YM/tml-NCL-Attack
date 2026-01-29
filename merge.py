import os
import glob
import json
import pandas as pd
import numpy as np

# --- 설정 ---
RESULT_DIRS = {
    "NCL": "logs/ncl_results",          # NCL 결과 경로
    "Standard": "logs/standard_results" # Standard 결과 경로
}
OUTPUT_CSV = "paper_table_results.csv"

# 1. 논문 스타일에 맞게 이름 매핑
NAME_MAPPING = {
    # Fusion 전략 이름 변경
    "SimpleAvg": "Ens",
    "G-CRA": "Ours",
    "MI-CWA": "CWA",
    "MICWA": "CWA",
    # Base Attack 이름 순서 정렬용 (정렬 키로 사용)
    "I-FGSM": 0,
    "MI-FGSM": 1,
    "DI-FGSM": 2,
    "DI-MI-FGSM": 3
}

# 2. 모델 그룹 정의 (사용자가 실험한 모델 기준)
VICTIM_GROUPS = {
    "ViTs": ["ViT-B", "Swin-B"],
    "CNNs": ["ResNet-152", "DenseNet-201"]
}

def load_data():
    data_list = []
    print("🔍 Reading result files...")
    
    for source_type, dir_path in RESULT_DIRS.items():
        if not os.path.exists(dir_path):
            continue
            
        json_files = glob.glob(os.path.join(dir_path, "**/*.json"), recursive=True)
        
        for filepath in json_files:
            try:
                with open(filepath, 'r') as f:
                    entry = json.load(f)
                
                # 데이터 추출
                base_attack = entry.get('attack', 'Unknown')
                fusion = entry.get('fusion', 'Ens')
                victim = entry.get('victim', 'Unknown')
                asr = entry.get('asr', 0.0)
                
                # Standalone (fusion=None) 처리
                if fusion is None or fusion == 'None' or fusion == 'SimpleAvg':
                    fusion = "Ens"
                
                # 이름 매핑 (G-CRA -> Ours 등)
                fusion_display = NAME_MAPPING.get(fusion, fusion)
                
                data_list.append({
                    "Source": source_type,
                    "Base": base_attack,
                    "Attack": fusion_display,
                    "Victim": victim,
                    "ASR": asr
                })
            except Exception as e:
                print(f"❌ Error parsing {filepath}: {e}")
                
    return pd.DataFrame(data_list)

def create_table(df):
    if df.empty:
        print("❌ No data found.")
        return

    # 1. 피벗 테이블 생성 (행: Source, Base, Attack / 열: Victim)
    pivot_df = df.pivot_table(
        index=["Source", "Base", "Attack"], 
        columns="Victim", 
        values="ASR"
    ).reset_index()

    # 2. 컬럼 존재 여부 확인 및 0.0 처리
    all_victims = VICTIM_GROUPS["ViTs"] + VICTIM_GROUPS["CNNs"]
    for v in all_victims:
        if v not in pivot_df.columns:
            pivot_df[v] = np.nan # 없는 모델은 NaN 처리

    # 3. 그룹별 평균 계산
    # ViT Avg
    vit_cols = [c for c in VICTIM_GROUPS["ViTs"] if c in pivot_df.columns]
    pivot_df["ViT Avg"] = pivot_df[vit_cols].mean(axis=1)
    
    # CNN Avg
    cnn_cols = [c for c in VICTIM_GROUPS["CNNs"] if c in pivot_df.columns]
    pivot_df["CNN Avg"] = pivot_df[cnn_cols].mean(axis=1)

    # 4. 컬럼 순서 재배치 (논문 스타일: ViTs -> ViT Avg -> CNNs -> CNN Avg)
    final_cols = ["Source", "Base", "Attack"] + \
                 VICTIM_GROUPS["ViTs"] + ["ViT Avg"] + \
                 VICTIM_GROUPS["CNNs"] + ["CNN Avg"]
    
    pivot_df = pivot_df[final_cols]

    # 5. 행 정렬 (Base Attack 순서 -> Attack 전략 순서)
    # 정렬을 위해 임시 랭크 컬럼 생성
    pivot_df["Base_Rank"] = pivot_df["Base"].map(lambda x: NAME_MAPPING.get(x, 99))
    
    # Attack 정렬 순서 정의 (Ens -> SVRE -> AdaEA -> CWA -> SMER -> Ours)
    attack_order = ["Ens", "SVRE", "AdaEA", "CWA", "SMER", "Ours"]
    pivot_df["Attack_Rank"] = pivot_df["Attack"].map(
        lambda x: attack_order.index(x) if x in attack_order else 99
    )
    
    # 정렬 수행
    pivot_df = pivot_df.sort_values(by=["Source", "Base_Rank", "Attack_Rank"])
    
    # 임시 컬럼 삭제
    pivot_df = pivot_df.drop(columns=["Base_Rank", "Attack_Rank"])

    return pivot_df

def main():
    df = load_data()
    final_table = create_table(df)
    
    if final_table is not None:
        # CSV 저장
        final_table.to_csv(OUTPUT_CSV, index=False)
        print(f"\n✅ Table saved to '{OUTPUT_CSV}'")
        
        # 터미널 출력 포맷팅
        pd.options.display.float_format = '{:.1f}'.format
        pd.options.display.max_rows = 100
        pd.options.display.width = 1000
        
        print("\n" + "="*100)
        print("📄 Paper-Style Experiment Results")
        print("="*100)
        
        # Source별로 나누어 출력 (NCL vs Standard)
        for source in final_table["Source"].unique():
            print(f"\n>>> Source Model: {source}")
            sub_df = final_table[final_table["Source"] == source].drop(columns=["Source"])
            print(sub_df.to_string(index=False))
            print("-" * 100)

if __name__ == "__main__":
    main()