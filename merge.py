import os
import json
import glob
import pandas as pd
import warnings

# 경고 메시지 무시 (깔끔한 출력을 위해)
warnings.filterwarnings("ignore")

# 설정: 결과가 저장된 폴더 (bash 파일에서 설정한 경로)
LOG_DIR = "logs/ncl_final_results"

# Victim 모델 그룹 정의
VITS = ['ViT-B', 'Swin-B']
CNNS = ['ResNet-152', 'DenseNet-201']

def collect_data(log_dir):
    # 하위 폴더까지 모든 .json 파일 검색
    files = glob.glob(os.path.join(log_dir, "**/*.json"), recursive=True)
    
    if not files:
        print(f"❌ No JSON files found in {log_dir}")
        return pd.DataFrame()

    records = []
    print(f">>> Found {len(files)} result files. Processing...")

    for f in files:
        try:
            with open(f, 'r') as json_file:
                data = json.load(json_file)
                
                # Fusion 이름 정리 (SimpleAvg -> Ens)
                fusion = data.get('fusion', 'Unknown')
                if fusion == 'SimpleAvg':
                    fusion = 'Ens'
                
                records.append({
                    'Base Attack': data.get('attack', 'Unknown'),
                    'Fusion': fusion,
                    'Victim': data.get('victim', 'Unknown'),
                    'ASR': float(data.get('asr', 0.0))
                })
        except Exception as e:
            print(f"⚠️ Error reading {f}: {e}")

    return pd.DataFrame(records)

def process_table(df):
    if df.empty:
        return None

    # Pivot Table 생성 (행: 공격+융합, 열: Victim, 값: ASR)
    pivot = df.pivot_table(
        index=['Base Attack', 'Fusion'], 
        columns='Victim', 
        values='ASR', 
        aggfunc='mean'
    )
    
    # 존재하는 컬럼만 필터링
    existing_vits = [c for c in VITS if c in pivot.columns]
    existing_cnns = [c for c in CNNS if c in pivot.columns]
    
    # 평균 계산
    if existing_vits:
        pivot['ViT Avg'] = pivot[existing_vits].mean(axis=1)
    if existing_cnns:
        pivot['CNN Avg'] = pivot[existing_cnns].mean(axis=1)
        
    # 전체 평균 (Total Avg)
    all_victims = existing_vits + existing_cnns
    if all_victims:
        pivot['Total Avg'] = pivot[all_victims].mean(axis=1)

    # 컬럼 순서 정렬 (보기 좋게)
    desired_order = ['ViT-B', 'Swin-B', 'ViT Avg', 'ResNet-152', 'DenseNet-201', 'CNN Avg', 'Total Avg']
    final_cols = [c for c in desired_order if c in pivot.columns]
    pivot = pivot[final_cols]

    # 인덱스 리셋 및 정렬 (I-FGSM -> MI-FGSM -> DI-MI-FGSM 순서)
    pivot = pivot.reset_index()
    
    # 정렬 순서 매핑
    attack_order = {'I-FGSM': 0, 'MI-FGSM': 1, 'DI-MI-FGSM': 2}
    pivot['sort_key'] = pivot['Base Attack'].map(attack_order).fillna(99)
    
    # 융합 전략 정렬 (Ens -> ... -> NAMEA)
    # pivot = pivot.sort_values(by=['sort_key', 'Fusion']) # 알파벳 순
    pivot = pivot.sort_values(by=['sort_key']) 
    pivot = pivot.drop('sort_key', axis=1)

    return pivot

if __name__ == "__main__":
    df_raw = collect_data(LOG_DIR)
    
    if not df_raw.empty:
        final_table = process_table(df_raw)
        
        # 콘솔 출력 포맷 설정
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 1000)
        pd.set_option('display.float_format', '{:.2f}'.format)
        
        print("\n" + "="*100)
        print(" 📊 NCL Experiment Results Summary (Input Grad + Soft Shield + Capacity)")
        print("="*100)
        
        # 마크다운 포맷으로 출력 (복사해서 바로 쓰기 좋음)
        print(final_table.to_markdown(index=False, floatfmt=".1f"))
        print("="*100)
        
        # CSV 저장
        output_csv = "ncl_final_summary.csv"
        final_table.to_csv(output_csv, index=False, float_format='%.2f')
        print(f"✅ Summary saved to '{output_csv}'")
    else:
        print("❌ No data to process.")