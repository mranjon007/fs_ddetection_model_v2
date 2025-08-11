#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, sys, warnings
warnings.filterwarnings("ignore")
from onnx import numpy_helper
import onnx
from onnx import helper, shape_inference
import onnxruntime as ort
import numpy as np
from glob import glob
from PIL import Image
import cv2

# ───────────────────────── 이미지 전처리 ──────────────────────────
def preprocess_image(path, size=(224, 224)):
    img = Image.open(path).convert("L").resize(size, Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0        # [H,W] 0~1
    # cv2.imshow("preview", arr)
    print(f"[{os.path.basename(path)}] min={arr.min():.3f} max={arr.max():.3f}")

    arr = arr[None, None, ...]        # (1,1,H,W)
    return arr.astype(np.float32)

# ───────────────────────── ReLU 출력 추가 유틸 ─────────────────────
def add_all_relu_outputs(src_model, dst_model):
    model = onnx.load(src_model)
    g = model.graph
    existed = {o.name for o in g.output}

    added = 0
    for n in g.node:
        if n.op_type == "Relu":
            for t in n.output:                # 보통 하나
                if t not in existed:
                    g.output.append(helper.ValueInfoProto(name=t))
                    added += 1

    print(f"★ ReLU 출력 {added}개 graph.output에 추가")

    model = shape_inference.infer_shapes(model)
    onnx.save(model, dst_model)
    print(f"✔ saved: {dst_model}")
    
def print_conv_weights(graph):
    
    init_map = {init.name: numpy_helper.to_array(init) for init in g.initializer}
    idx=0
    for node in graph.node:
        idx += 1
        if node.op_type == "Conv":
            # Conv 의 두 번째 입력이 weight 텐서
            weight_name = node.input[1]
            w = init_map.get(weight_name)
            if w is None:
                print(f"{idx}. '{node.name}'  →  weight not found (maybe external)")
                continue

            mn, mx, mean, std = w.min(), w.max(), w.mean(), w.std()
            print(f"{idx}. Conv Node: '{node.name}'")
            print(f"   - Weight Tensor Name: '{weight_name}'")
            print(f"   - Shape: {tuple(w.shape)}")
            print(f"   - Min: {mn:.6f}")
            print(f"   - Max: {mx:.6f}")
            print(f"   - Avg: {mean:.6f}")
            print(f"   - Std Dev: {std:.6f}\n")
            

# ───────────────────────── 메인 루틴 ────────────────────────────
if __name__ == "__main__":
    img_dir  = "/home/apetech2/Datasets/license_plate/num_plate/val/finetree_241022_khd"
    img_list = sorted(glob(os.path.join(img_dir, "*.png")))

    base_onnx = "./ckpts_backups/best_392_yolov6n_sgd_eval_acc_97.96_loss_0.2563_simplified.onnx"
    relu_onnx = "./ckpts_backups/best_392_yolov6n_with_relu.onnx"
    
    model = onnx.load(base_onnx)
    g = model.graph
    print_conv_weights(g)
    
    # ❶ 모델에 모든 ReLU 출력 등록
    if not os.path.exists(relu_onnx):
        add_all_relu_outputs(base_onnx, relu_onnx)
        
        

    # ❷ 세션 생성
    sess       = ort.InferenceSession(relu_onnx, providers=["CPUExecutionProvider"])
    in_name    = sess.get_inputs()[0].name
    relu_names = [o.name for o in sess.get_outputs()]  # graph.output = ReLU + head output
    print(f"총 ReLU 출력 수: {len(relu_names)}\n")

    # ❸ 이미지별 추론 & 통계
    for path in img_list:
        x = preprocess_image(path)
        outs = sess.run(relu_names, {in_name: x})     # 순서 = relu_names

        print("\n--- ReLU Activation Outputs ---")
        for idx, (name, arr) in enumerate(zip(relu_names, outs), 1):
            arr = np.asarray(arr, dtype=np.float32)
            print(f"{idx}. ReLU Node Output Name: '{name}'")
            print(f"   - Shape: {tuple(arr.shape)}")
            print(f"   - Min: {arr.min():.4f}")
            print(f"   - Max: {arr.max():.4f}")
            print(f"   - Avg: {arr.mean():.4f}")
            print(f"   - Std Dev: {arr.std():.4f}\n")

        # ESC 누르면 종료, 그 외 아무 키면 다음 이미지
        if cv2.waitKey(0) == 27:
            break

    cv2.destroyAllWindows()