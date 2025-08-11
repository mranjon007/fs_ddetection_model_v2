import os, sys, re
import onnxruntime as ort
ort.set_default_logger_severity(3)
import torch
import cv2
from torch.utils.data import DataLoader
import numpy as np
from collections import Counter, defaultdict
from Levenshtein import distance as levenshtein_distance  # 편집 거리 사용
from evaluate_lpr_yolov6_with_onnx import VAL_DATA_DIRS, SAVE_DIR

sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))

from data.fs_lpr_data.fs_lpr_dataset import LPRDataset, lpr_class_dict, lpr_class_reverse_dict
import utils.im_utils as im_utils
import warnings
warnings.filterwarnings("ignore")

# 🚨 잘못된 예측에서 차량번호 추출 (파일명 기반 매칭)
wrong_predictions_dict = {}

file_list = os.listdir(SAVE_DIR)
for filename in file_list:
    match = re.search(r'wrong_(\d+)_(.*?)\.jpg', filename)
    if match:
        predicted_plate = match.group(2)  # 모델이 예측한 차량번호
        wrong_predictions_dict[predicted_plate] = filename  # 차량번호 기준으로 저장

print(f"✔ wrong 폴더 내 파일 수량: {len(file_list)}\n")
print(f"✔ 잘못된 예측 차량번호 수량: {len(wrong_predictions_dict)}\n")
# print("❌ 잘못된 예측 차량번호 리스트:\n", wrong_predictions_dict[predicted_plate])

# 🚨 검증 데이터셋에서 정답 차량번호 가져오기
lpr_test_dataset = LPRDataset(VAL_DATA_DIRS.get('nipa'), lpr_class_dict)

true_labels_set = set()  # 정답 차량번호를 저장하는 집합 (중복 제거)

for _, labels in lpr_test_dataset:
    labels = labels.numpy().reshape(-1)
    correct_chars = ''.join([lpr_class_reverse_dict[l] for l in labels if l > 0])
    true_labels_set.add(correct_chars)  # 정답 차량번호 저장 (중복 제거)

print(f"✔ 정답 차량번호 데이터셋 크기(고유 번호판 수):\n {len(true_labels_set)}")

# 🚨 정확한 정답-오답 비교 (Levenshtein 거리 기반 매칭)
comparison = []
for predicted_plate in wrong_predictions_dict.keys():
    # 🔹 정답 차량번호 중에서 가장 가까운 값 찾기
    closest_match = min(true_labels_set, key=lambda true_label: levenshtein_distance(predicted_plate, true_label))
    comparison.append((closest_match, predicted_plate))

print(f"📌 정확한 정답-오답 비교 리스트:\n, {comparison}")

# 🚨 오류 분석
mistake_patterns = []
mistake_by_position = defaultdict(list)

for true_label, wrong_label in comparison:
    for i in range(min(len(true_label), len(wrong_label))):
        if true_label[i] != wrong_label[i]:
            mistake_patterns.append((true_label[i], wrong_label[i]))
            mistake_by_position[i].append((true_label[i], wrong_label[i]))

# 자주 틀리는 문자 분석
mistake_counts = Counter(mistake_patterns)
print("❗ 자주 틀리는 문자 패턴:\n", mistake_counts.most_common(1000))

# 위치별 자주 틀리는 문자 패턴
print("\n🔍 위치별 자주 틀리는 문자 패턴:")
for position, mistakes in mistake_by_position.items():
    mistake_counts = Counter(mistakes)
    print(f"🚩 위치 {position}: {mistake_counts.most_common(1000)}")
