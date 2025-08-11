import argparse
import time
import sys
import os
import warnings
warnings.filterwarnings("ignore")
import torch
import torch.nn as nn
import onnx

ROOT = os.getcwd()
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))
from yolov6.models.yolo import *
from yolov6.models.effidehead import Detect
from yolov6.layers.common import *
from yolov6.utils.events import LOGGER
from yolov6.utils.checkpoint import load_checkpoint
from io import BytesIO

import onnxruntime as ort
import torch
import cv2
import numpy as np



from data.scripts.pgs_yolo import PGSDetection, PGS_CLASSES, PGS_ROOT_EVAL, PGS_COLORS
import utils.im_utils as im_utils

######################################## SETTINGS #####################################
DISPLAY = 1  # 0: Display ON, 1: Display OFF
COLOR_MODE = 'gray'  # 'gray' or 'color'
INPUT_MODE = 'split'  # 'split' or 'whole'

MODEL_PATHS = {
    # 'gray' : "./runs/train/first_ckpt/weights/best_ckpt.onnx",
    # 'gray' : "./runs/train/exp3/weights/best_ckpt.onnx",
    'gray' : "./runs/train/exp3/weights/best_ckpt.onnx",
    'color' : "./weights/yolov6n.onnx",
    # 'gray': "D:\\005_model\\01_fintree\\yolov6\\yolov6v3_first\\onnx\\gray_best_ckpt.onnx",
    # 'color': "D:\\005_model\\01_fintree\\yolov6\\yolov6v3_first\\onnx\\color_yolov6n.onnx",
}

CONF_THRESHOLDS = {

    'gray': 0.35,
    'color': 0.5

}

# _CONF_THRESHOLDS = 0.5
#######################################################################################


def preprocess_image(img, start_x, start_y, input_w, input_h, mode=COLOR_MODE):
    cropped_img = img[start_y:start_y+input_h, start_x:start_x+input_w].copy()

    letter_img, ratio, dwdh = im_utils.letterbox(cropped_img)

    if mode == 'gray':
        processed_img = cv2.cvtColor(letter_img, cv2.COLOR_BGR2GRAY)[..., np.newaxis]
    else:  # color
        processed_img = cv2.cvtColor(letter_img, cv2.COLOR_BGR2RGB)  # BGR to RGB

    # 입력 형식 변환
    inp = np.ascontiguousarray(processed_img.astype(np.float32)/255.0)
    inp = inp.transpose(2, 0, 1)  # HWC -> CHW
    inp = np.expand_dims(inp, axis=0)  # 배치 차원 추가

    return inp, ratio, dwdh, cropped_img

def process_detections(boxes, conf, class_id, start_x, start_y, cropped_img):
    bboxes = []
    for it_bbox, bbox in enumerate(boxes):
        if DISPLAY == 0:  # DISPLAY가 0일 때만 그리기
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
    REQUIRED_CLASSES = ['person', 'vehicle', 'motor', 'licenseplate']
    REQUIRED_CLASS_IDS = [PGS_CLASSES.index(cls) for cls in REQUIRED_CLASSES if cls in PGS_CLASSES]

    valid_class_mask = np.isin(class_id, REQUIRED_CLASS_IDS)
    if not valid_class_mask.all():
        invalid_ids = class_id[~valid_class_mask]
        class_id = class_id[valid_class_mask]
        boxes_raw = boxes_raw[valid_class_mask]
        conf_final = conf_final[valid_class_mask]

    class_id = [REQUIRED_CLASS_IDS.index(id_) for id_ in class_id]

    return boxes_raw, conf_final, class_id

if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='./yolov6s.pt', help='weights path')
    parser.add_argument('--img-size', nargs='+', type=int, default=[640, 640], help='image size, the order is: height width')  # height, width
    parser.add_argument('--batch-size', type=int, default=1, help='batch size')
    parser.add_argument('--half', action='store_true', help='FP16 half-precision export')
    parser.add_argument('--inplace', action='store_true', help='set Detect() inplace=True')
    parser.add_argument('--simplify', action='store_true', help='simplify onnx model')
    parser.add_argument('--dynamic-batch', action='store_true', help='export dynamic batch onnx model')
    parser.add_argument('--end2end', action='store_true', help='export end2end onnx')
    parser.add_argument('--trt-version', type=int, default=8, help='tensorrt version')
    parser.add_argument('--ort', action='store_true', help='export onnx for onnxruntime')
    parser.add_argument('--with-preprocess', action='store_true', help='export bgr2rgb and normalize')
    parser.add_argument('--topk-all', type=int, default=100, help='topk objects for every images')
    parser.add_argument('--iou-thres', type=float, default=0.65, help='iou threshold for NMS')
    parser.add_argument('--conf-thres', type=float, default=0.5, help='conf threshold for NMS')
    parser.add_argument('--device', default='0', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--export', action='store_true', help='for NOVATEK export')
    args = parser.parse_args()
    args.img_size *= 2 if len(args.img_size) == 1 else 1  # expand
    print(args)
    t = time.time()

    # Check device
    cuda = args.device != 'cpu' and torch.cuda.is_available()
    device = torch.device(f'cuda:{args.device}' if cuda else 'cpu')
    assert not (device.type == 'cpu' and args.half), '--half only compatible with GPU export, i.e. use --device 0'
    # Load PyTorch model
    model = load_checkpoint(args.weights, map_location=device, inplace=True, fuse=True)  # load FP32 model
    if args.export:
        model.detect.export = True  # set Detect() layer export=True
    
    for layer in model.modules():
        if isinstance(layer, RepVGGBlock):
            layer.switch_to_deploy()
        elif isinstance(layer, nn.Upsample) and not hasattr(layer, 'recompute_scale_factor'):
            layer.recompute_scale_factor = None  # torch 1.11.0 compatibility
    # Input
    # img = torch.zeros(args.batch_size, 3, *args.img_size).to(device)  # image size(1,3,320,192) iDetection
    img = torch.zeros(args.batch_size, 1, *args.img_size).to(device)  # image size(1,3,320,192) iDetection

    # Update model
    if args.half:
        img, model = img.half(), model.half()  # to FP16
    model.eval()
    for k, m in model.named_modules():
        if isinstance(m, ConvModule):  # assign export-friendly activations
            if hasattr(m, 'act') and isinstance(m.act, nn.SiLU):
                m.act = SiLU()
        elif isinstance(m, Detect):
            m.inplace = args.inplace
    dynamic_axes = None
    if args.dynamic_batch:
        args.batch_size = 'batch'
        dynamic_axes = {
            'images' :{
                0:'batch',
            },}
        if args.end2end:
            output_axes = {
                'num_dets': {0: 'batch'},
                'det_boxes': {0: 'batch'},
                'det_scores': {0: 'batch'},
                'det_classes': {0: 'batch'},
            }
        else:
            output_axes = {
                'outputs': {0: 'batch'},
            }
        dynamic_axes.update(output_axes)

    if args.end2end:
        from yolov6.models.end2end import End2End
        model = End2End(model, max_obj=args.topk_all, iou_thres=args.iou_thres,score_thres=args.conf_thres,
                        device=device, ort=args.ort, trt_version=args.trt_version, with_preprocess=args.with_preprocess)
    # print("===================")
    # print(model)
    # print("===================")
    
    from torch.quantization import PerChannelMinMaxObserver, QConfig, prepare, convert
    import torch
    from torch.quantization import MinMaxObserver

    class LogScaleObserver(PerChannelMinMaxObserver):
        def __init__(self, epsilon=1e-6, **kwargs):
            super(LogScaleObserver, self).__init__(**kwargs)
            self.epsilon = epsilon

        def forward(self, x):
            if self.is_statically_observed:
                return x
            x = x.detach()
            # 로그 변환 (절대값을 취하고 작은 값을 피하기 위해 epsilon 추가)
            x_log = torch.log(torch.abs(x) + self.epsilon)
            # 각 채널별 min과 max 계산
            # assuming x has shape [batch, channels, ...]
            # Flatten except channel dimension
            x_log = x_log.permute(1, 0, 2, 3).contiguous().view(x.size(1), -1)
            min_vals = x_log.min(dim=1)[0]
            max_vals = x_log.max(dim=1)[0]
            self.min_val = min_vals
            self.max_val = max_vals
            self.is_statically_observed = True
            return x

    # 모델에 적용
    
    
    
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

    ort_session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])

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
    eval_dir = os.path.join(parent_dir, 'eval')
    os.makedirs(eval_dir, exist_ok=True)

    total_mAP = 0.0
    cnt_mAP = 0

    for it_sample in range(len(dataset)):
        try:
            img, target = next(it_dataset)
        except StopIteration:
            print("Dataset iteration completed.")
            break

        
