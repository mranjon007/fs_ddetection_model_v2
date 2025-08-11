import os
import sys
import onnxruntime as ort
import torch
import cv2
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))

from data.scripts.pgs_yolo import PGSDetection, PGS_CLASSES, PGS_ROOT_EVAL, PGS_COLORS
import utils.im_utils as im_utils

######################################## SETTINGS #####################################
DISPLAY = 0  # 0: Display OFF, 1: Display ON
COLOR_MODE = 'color'  # 'gray' or 'color'
INPUT_MODE = 'whole'  # 'split' or 'whole'

MODEL_PATHS = {
    # 'gray' : "./runs/train/first_ckpt/weights/best_ckpt.onnx",
    # 'gray' : "./runs/train/exp23/weights/best_ckpt.onnx",
    # 'gray' : "./runs/train/exp19/weights/best_ckpt.onnx",
    # 'color' : "./weights/yolov6n.onnx",
    # 'color' : "./runs/train/exp31/weights/last_ckpt.onnx",
    # 'gray': "D:\\005_model\\01_fintree\\yolov6\\yolov6v3_first\\onnx\\gray_best_ckpt.onnx",
    # 'color': "D:\\005_model\\01_fintree\\yolov6\\yolov6v3_first\\onnx\\color_yolov6n.onnx",
    # 'color':"./runs/train/exp33/weights/best_ckpt.onnx"
    # 'color':"./runs/train/exp15/weights/best_ckpt.onnx"
    'color':"./runs/train/exp13/weights/nipa_exp13_od_best_ckpt.onnx"
}

CONF_THRESHOLDS = {

    'gray': 0.40,
    'color': 0.3

}

# _CONF_THRESHOLDS = 0.5
#######################################################################################

def get_box_edges(box):
    left, top = box[0], box[1]
    right, bottom = left + box[2], top + box[3]
    return left, top, right, bottom

def compute_inclusion(box1, box2):
    left1, top1, right1, bottom1 = get_box_edges(box1)
    left2, top2, right2, bottom2 = get_box_edges(box2)

    inter_left, inter_right = max(left1, left2), min(right1, right2)
    inter_top, inter_bottom = max(top1, top2), min(bottom1, bottom2)

    inter_width, inter_height = inter_right - inter_left, inter_bottom - inter_top
    if inter_width <= 0 or inter_height <= 0:
        return 0.0

    inter_area = inter_width * inter_height
    area1 = box1[2] * box1[3]

    return inter_area / area1

def delete_occlusion(a_bboxes, b_bboxes):
    removed_boxes = 0

    for boxA in a_bboxes:
        if boxA[5] == 0:  # conf 값이 0인 경우 스킵
            continue

        for boxB in b_bboxes:
            if boxB[5] == 0:  # conf 값이 0인 경우 스킵
                continue

            if boxA[4] != boxB[4]:  # 클래스가 다른 경우 스킵
                continue

            inclusionAinB = compute_inclusion(boxA, boxB)
            inclusionBinA = compute_inclusion(boxB, boxA)

            if inclusionAinB >= 0.8 or inclusionBinA >= 0.8:
                areaA = boxA[2] * boxA[3]
                areaB = boxB[2] * boxB[3]

                if areaA < areaB:
                    boxA[5] = 0  # boxA 제거 (conf 값을 0으로 설정)
                else:
                    boxB[5] = 0  # boxB 제거 (conf 값을 0으로 설정)

                removed_boxes += 1

    return removed_boxes

def compute_iou(box1, box2):
    left1, top1, right1, bottom1 = box1[0], box1[1], box1[0] + box1[2], box1[1] + box1[3]
    left2, top2, right2, bottom2 = box2[0], box2[1], box2[0] + box2[2], box2[1] + box2[3]

    inter_left = max(left1, left2)
    inter_right = min(right1, right2)
    inter_top = max(top1, top2)
    inter_bottom = min(bottom1, bottom2)

    inter_width = inter_right - inter_left
    inter_height = inter_bottom - inter_top

    if inter_width <= 0 or inter_height <= 0:
        return 0.0

    inter_area = inter_width * inter_height
    area1 = box1[2] * box1[3]
    area2 = box2[2] * box2[3]

    union_area = area1 + area2 - inter_area
    return inter_area / union_area

def calculate_map(pre_boxes, gt_boxes, iou_thres=0.5, confidence_thres=None):
    if confidence_thres is None:
        confidence_thres = CONF_THRESHOLDS[COLOR_MODE]
    pre_boxes = [box for box in pre_boxes if box[5] >= confidence_thres]

    gt_matched = [0] * len(gt_boxes)
    pre_boxes = sorted(pre_boxes, key=lambda x: x[5], reverse=True)

    true_positives = 0
    false_positives = 0

    for pre_box in pre_boxes:
        best_iou = 0.0
        best_gt_idx = -1

        for i, gt_box in enumerate(gt_boxes):
            if gt_box[4] != pre_box[4]:  # 클래스가 다르면 스킵
                continue

            iou = compute_iou(pre_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = i

        if best_iou >= iou_thres and best_gt_idx != -1 and gt_matched[best_gt_idx] == 0:
            true_positives += 1
            gt_matched[best_gt_idx] = 1
        else:
            false_positives += 1

    num_gt_boxes = len(gt_boxes)
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / num_gt_boxes if num_gt_boxes > 0 else 0

    mAP = precision * recall
    return mAP

def preprocess_image(img, start_x, start_y, input_w, input_h, mode=COLOR_MODE):
    cropped_img = img[start_y:start_y+input_h, start_x:start_x+input_w].copy()

    letter_img, ratio, dwdh = im_utils.letterbox(cropped_img)

    if mode == 'gray':
        processed_img = cv2.cvtColor(letter_img, cv2.COLOR_BGR2GRAY)[..., np.newaxis]
    else:  # color
        processed_img = cv2.cvtColor(letter_img, cv2.COLOR_BGR2RGB)  # BGR to RGB
        # processed_img = letter_img.copy()
        

    # 입력 형식 변환
    inp = np.ascontiguousarray(processed_img.astype(np.float32)/255.0)
    inp = inp.transpose(2, 0, 1)  # HWC -> CHW
    inp = np.expand_dims(inp, axis=0)  # 배치 차원 추가

    return inp, ratio, dwdh, cropped_img

def process_detections(boxes, conf, class_id, start_x, start_y, cropped_img):
    bboxes = []
    for it_bbox, bbox in enumerate(boxes):
        if DISPLAY == 1:  # DISPLAY가 1일 때만 그리기
            qx1, qy1, qx2, qy2 = map(int, bbox)
            if COLOR_MODE == 'gray':
                color = (0, 0, 255)  # BGR 빨간색
            else:
                color = (255, 0, 0)  # BGR 파란색
            cv2.rectangle(cropped_img, (qx1, qy1), (qx2, qy2), color, 2)

        x1 = bbox[0] + start_x
        y1 = bbox[1] + start_y
        x2 = bbox[2] + start_x
        y2 = bbox[3] + start_y
        bboxes.append([x1, y1, x2-x1, y2-y1, class_id[it_bbox], conf[it_bbox]])

    return bboxes

def process_predictions(preds, conf_thres=CONF_THRESHOLDS[COLOR_MODE]):

    if len(preds.shape) == 4:
        preds = preds[0].transpose(2, 1, 0).reshape(-1, preds.shape[3])
    elif len(preds.shape) == 3:
        preds = preds[0].reshape(-1, preds.shape[2])
    elif len(preds.shape) == 2:
        pass  # 이미 [N, 84] 형상
    else:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int64)


    conf = preds[:, 4]
    mask = conf > conf_thres

    if not mask.any():
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int64)

    boxes_raw = preds[mask, :4].clip(0, 1)  # [num_boxes, 4]
    conf_final = conf[mask].numpy()  # [num_boxes]
    class_id = preds[mask, 5:].argmax(1).numpy()  # [num_boxes]

    # 필요한 클래스만 필터링
    REQUIRED_CLASSES = list(PGS_CLASSES)  # ['person', 'vehicle', 'motor', 'licenseplate', 'flame', 'smoke']
    REQUIRED_CLASS_IDS = [PGS_CLASSES.index(cls) for cls in REQUIRED_CLASSES]

    # REQUIRED_CLASSES = ['person', 'vehicle', 'motor', 'licenseplate']
    # REQUIRED_CLASS_IDS = [PGS_CLASSES.index(cls) for cls in REQUIRED_CLASSES if cls in PGS_CLASSES]

    valid_class_mask = np.isin(class_id, REQUIRED_CLASS_IDS)
    if not valid_class_mask.all():
        invalid_ids = class_id[~valid_class_mask]
        # class_id = class_id[valid_class_mask]
        boxes_raw = boxes_raw[valid_class_mask]
        conf_final = conf_final[valid_class_mask]

    # class_id = [REQUIRED_CLASS_IDS.index(id_) for id_ in class_id]

    return boxes_raw, conf_final, class_id

if __name__ == '__main__':
    print(f"Color Mode set to: {COLOR_MODE}")
    print(f"Input Mode set to: {INPUT_MODE}")

    model_path = MODEL_PATHS.get(COLOR_MODE)
    if model_path is None:
        print(f"No model defined for COLOR_MODE='{COLOR_MODE}' and INPUT_MODE='{INPUT_MODE}'. Exiting.")
        sys.exit(1)
    print(f"Using model: {model_path}")

    dataset = PGSDetection(PGS_ROOT_EVAL, target_transform=True)
    print(f"Length of dataset: {len(dataset)}")
    it_dataset = iter(dataset)

    # ort_session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    
    ######### nipa ###########
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 4
    sess_options.inter_op_num_threads = 1
    ort_session = ort.InferenceSession(model_path, sess_options, providers=['CUDAExecutionProvider'])
    ######### nipa ###########
    
    input_shape = (1, 3, 640, 640) if COLOR_MODE == 'color' else (1, 1, 640, 640)

    feature_shape = [
        torch.randn(1, 64, 80, 80),
        torch.randn(1, 128, 40, 40),
        torch.randn(1, 256, 20, 20)
    ]

    fpn_strides = [8, 16, 32]
    anchor_points, stride_tensor = im_utils.generate_anchors_minimal(
        feature_shape, fpn_strides, 0.5, 'cpu'
    )

    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    # eval_dir = os.path.join(parent_dir, 'eval/antkr_pgs')
    eval_dir = os.path.join(parent_dir, 'eval/antkr_fire')
    os.makedirs(eval_dir, exist_ok=True)

    total_mAP = 0.0
    cnt_mAP = 0

    for it_sample in range(len(dataset)):
        try:
            img, target = next(it_dataset)
        except StopIteration:
            print("Dataset iteration completed.")
            break

        merge_bbox = []

        if INPUT_MODE == 'whole':
            # 전체 이미지 처리
            input_w, input_h = img.shape[1], img.shape[0]
            start_x, start_y = 0, 0
            inp, ratio, dwdh, cropped_img = preprocess_image(
                img, start_x, start_y, input_w, input_h, mode=COLOR_MODE
            )

            out = ort_session.run([i.name for i in ort_session.get_outputs()], {'images': inp})[0]
            outs = torch.from_numpy(out)

            boxes, conf, class_id = im_utils.decode_yolov6_exported(
                outs, anchor_points, stride_tensor,
                num_classes=6, conf_thresh=CONF_THRESHOLDS[COLOR_MODE], iou_thresh=0.5
            )

            boxes[:, 0:4:2] -= dwdh[0]
            boxes[:, 1:4:2] -= dwdh[1]
            boxes /= ratio

            bboxes = process_detections(boxes, conf, class_id, start_x, start_y, cropped_img)
            merge_bbox = [bbox for bbox in bboxes if bbox[5] != 0]
            
        elif INPUT_MODE == 'split':
            # 이미지 분할 처리
            quarter_w = img.shape[1] // 2
            quarter_h = img.shape[0] // 2
            w_overlay_cnt = 3
            quarter_bboxes = []

            for it_overlay in range(w_overlay_cnt * 2):
                start_x = (it_overlay % w_overlay_cnt) * (quarter_w // 2)
                start_y = (it_overlay // w_overlay_cnt) * quarter_h

                inp, ratio, dwdh, cropped_img = preprocess_image(
                    img, start_x, start_y, quarter_w, quarter_h, mode=COLOR_MODE
                )

                out = ort_session.run([i.name for i in ort_session.get_outputs()], {'images': inp})[0]
                outs = torch.from_numpy(out)
                out_reshape = outs.view(1, -1)
                # print(f"outs.shape: {outs.shape}")
                # for i in range(100):
                #     print(f"outs[{i}]: {out_reshape[0][i]:.3f}")
                

                boxes, conf, class_id = im_utils.decode_yolov6_exported(
                    outs, anchor_points, stride_tensor,
                    num_classes=5, conf_thresh=CONF_THRESHOLDS[COLOR_MODE], iou_thresh=0.5
                )

                boxes[:, 0:4:2] -= dwdh[0]
                boxes[:, 1:4:2] -= dwdh[1]
                boxes /= ratio

                bboxes = process_detections(boxes, conf, class_id, start_x, start_y, cropped_img)
                quarter_bboxes.append(bboxes)

            skip_indices = {2}
            for i in range(len(quarter_bboxes) - 1):
                if i in skip_indices:
                    continue
                delete_occlusion(quarter_bboxes[i], quarter_bboxes[i + 1])

            merge_bbox = [bbox for bboxes in quarter_bboxes for bbox in bboxes if bbox[5] != 0]
        else:
            continue

        for pred_obj in merge_bbox: # pred draw
            x1, y1, w, h, cls, conf_val = pred_obj
            x1, y1, w, h = map(int, [x1, y1, w, h])
            if 0 <= int(cls) < len(PGS_CLASSES):
                cls_name = PGS_CLASSES[int(cls)]
                cv2.putText(img, cls_name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 5)
                # cv2.rectangle(img, (x1, y1), (x1 + w, y1 + h), (0, 0, 255), 5)

                cv2.rectangle(img, (x1, y1), (x1 + w, y1 + h), PGS_COLORS[int(cls)], 5)
            else:
                print(f"Invalid class ID: {cls}")
        
        target_redefined = []
        for obj in target:  # GT draw
            x1, y1, x2, y2, cls = map(int, obj)
            if 0 <= int(cls) < len(PGS_CLASSES):
                cls_name = PGS_CLASSES[int(cls)]
                cv2.putText(img, cls_name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 0), 2)
                target_redefined.append([x1, y1, x2 - x1, y2 - y1, cls, 1.0])
            else:
                print(f"Invalid GT class ID: {cls}")
        
        current_mAP = calculate_map(merge_bbox, target_redefined, iou_thres=0.5, confidence_thres=0.3)
        total_mAP += current_mAP
        cnt_mAP += 1
        print(f"current mAP: |{current_mAP:.3f}| total mAP: |{total_mAP/cnt_mAP:.3f}|")
        pred_classes = [PGS_CLASSES[int(cls)] for cls in class_id]
        print(f"Predicted classes in frame {it_sample}: {pred_classes}")
        print(f"[INFO {it_sample}] GT 개수: {len(target_redefined)}, 예측 개수: {len(merge_bbox)}")
        cv2.imwrite(f"{eval_dir}/{it_sample}_{current_mAP:.3f}.jpg", img)

        # DISPLAY 설정에 따른 이미지 표시
        if DISPLAY == 1:
            cv2.imshow("img", img)
            waitkey = cv2.waitKey(0)

            if waitkey == ord('q'):
                break

    print(f" ########### total mAP: |{total_mAP/cnt_mAP:.3f}| ###########")
    cv2.destroyAllWindows()
