# 결과 취합용 간단 스크립트 (실험 끝나고 돌리세요)
import glob
import json
import pandas as pd

results = []
files = glob.glob("logs/results/*/*.json")

for f in files:
    with open(f, 'r') as json_file:
        data = json.load(json_file)
        results.append(data)

df = pd.DataFrame(results)
df.to_csv("final_results.csv", index=False)
print("Saved to final_results.csv")