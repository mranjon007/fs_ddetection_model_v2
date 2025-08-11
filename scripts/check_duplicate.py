import os
import yaml
import pandas as pd

# 📌 YAML 파일 경로 (실제 YAML 파일 경로 입력)
yaml_file_path = "../data/cfg/dataset_lpr.yaml"  # <== 필요에 따라 수정

# YAML 파일 읽기
with open(yaml_file_path, "r", encoding="utf-8") as file:
    data = yaml.safe_load(file)  # 파일 내용을 로드

# 파일 경로를 저장할 리스트
train_files = []
val_files = []

# 📌 특정 디렉터리 내 모든 파일 경로를 가져오는 함수
def get_file_paths(directory_list):
    file_paths = []
    for directory in directory_list:
        if os.path.exists(directory):  # 경로가 존재하는지 확인
            for root, _, files in os.walk(directory):
                for file in files:
                    file_paths.append(os.path.join(root, file))
        else:
            print(f"⚠️ 경로 없음: {directory}")  # 존재하지 않는 경로 경고 출력
    return file_paths

# train 및 val 데이터 경로에서 파일 목록 가져오기
train_files = get_file_paths(data.get('train', []))
val_files = get_file_paths(data.get('val', []))

# pandas DataFrame 생성
train_df = pd.DataFrame(train_files, columns=['train_file_paths'])
val_df = pd.DataFrame(val_files, columns=['val_file_paths'])

# 엑셀 파일로 저장
excel_filename = "dataset_files.xlsx"
with pd.ExcelWriter(excel_filename) as writer:
    train_df.to_excel(writer, sheet_name="Train_Files", index=False)
    val_df.to_excel(writer, sheet_name="Val_Files", index=False)

print(f"✅ 엑셀 파일이 생성되었습니다: {excel_filename}")
