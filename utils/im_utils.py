import cv2

def letterbox(im, new_shape=(640, 640), color=(114, 114, 114)):
    """
    Preprocess image. For details, see:    
    https://github.com/meituan/YOLOv6/issues/613
    """
    
    # Resize and pad image while meeting stride-multiple constraints
    shape = im.shape[:2]  # current shape [height, width]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

    # Compute padding
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding

    dw /= 2  # divide padding into 2 sides
    dh /= 2
    im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)  # add border
    return im, r, (dw, dh)

######
import pkg_resources as pkg
import torch
def check_version(current='0.0.0', minimum='0.0.0', name='version ', pinned=False, hard=False, verbose=False):
    # Check whether the package's version is match the required version.
    current, minimum = (pkg.parse_version(x) for x in (current, minimum))
    result = (current == minimum) if pinned else (current >= minimum)  # bool
    if hard:
        info = f'⚠️ {name}{minimum} is required by YOLOv6, but {name}{current} is currently installed'
        assert result, info  # assert minimum version requirement
    return result

torch_1_10_plus = check_version(torch.__version__, minimum='1.10.0')
print(f'torch_1_10_plus: {torch_1_10_plus}')
def generate_anchors(feats, fpn_strides, grid_cell_size=5.0, grid_cell_offset=0.5,  device='cpu', is_eval=False, mode='af'):
    '''Generate anchors from features.'''
    anchors = []
    anchor_points = []
    stride_tensor = []
    num_anchors_list = []
    assert feats is not None
    if is_eval:
        for i, stride in enumerate(fpn_strides):
            _, _, h, w = feats[i].shape
            shift_x = torch.arange(end=w, device=device) + grid_cell_offset
            shift_y = torch.arange(end=h, device=device) + grid_cell_offset
            shift_y, shift_x = torch.meshgrid(shift_y, shift_x, indexing='ij') if torch_1_10_plus else torch.meshgrid(shift_y, shift_x)
            anchor_point = torch.stack([shift_x, shift_y], axis=-1).to(torch.float)
            if mode == 'af': # anchor-free
                anchor_points.append(anchor_point.reshape([-1, 2]))
                stride_tensor.append(torch.full((h * w, 1), stride, dtype=torch.float, device=device))
            elif mode == 'ab': # anchor-based
                anchor_points.append(anchor_point.reshape([-1, 2]).repeat(3,1))
                stride_tensor.append(
                    torch.full(
                        (h * w, 1), stride, dtype=torch.float, device=device).repeat(3,1))
        anchor_points = torch.cat(anchor_points)
        stride_tensor = torch.cat(stride_tensor)
        return anchor_points, stride_tensor
    else:
        for i, stride in enumerate(fpn_strides):
            _, _, h, w = feats[i].shape
            cell_half_size = grid_cell_size * stride * 0.5
            shift_x = (torch.arange(end=w, device=device) + grid_cell_offset) * stride
            shift_y = (torch.arange(end=h, device=device) + grid_cell_offset) * stride
            shift_y, shift_x = torch.meshgrid(shift_y, shift_x, indexing='ij') if torch_1_10_plus else torch.meshgrid(shift_y, shift_x)
            anchor = torch.stack(
                [
                    shift_x - cell_half_size, shift_y - cell_half_size,
                    shift_x + cell_half_size, shift_y + cell_half_size
                ],
                axis=-1).clone().to(feats[0].dtype)
            anchor_point = torch.stack(
                [shift_x, shift_y], axis=-1).clone().to(feats[0].dtype)

            if mode == 'af': # anchor-free
                anchors.append(anchor.reshape([-1, 4]))
                anchor_points.append(anchor_point.reshape([-1, 2]))
            elif mode == 'ab': # anchor-based
                anchors.append(anchor.reshape([-1, 4]).repeat(3,1))
                anchor_points.append(anchor_point.reshape([-1, 2]).repeat(3,1))
            num_anchors_list.append(len(anchors[-1]))
            stride_tensor.append(
                torch.full(
                    [num_anchors_list[-1], 1], stride, dtype=feats[0].dtype))
        anchors = torch.cat(anchors)
        anchor_points = torch.cat(anchor_points).to(device)
        stride_tensor = torch.cat(stride_tensor).to(device)
        return anchors, anchor_points, num_anchors_list, stride_tensor

def generate_anchors_minimal(feats, fpn_strides, grid_cell_offset=0.5, device='cpu'):
    '''Generate anchors from features.'''
    anchor_points = []
    stride_tensor = []
    
    for i, stride in enumerate(fpn_strides):
        _, _, h, w = feats[i].shape
        shift_x = torch.arange(end=w, device=device) + grid_cell_offset
        shift_y = torch.arange(end=h, device=device) + grid_cell_offset
        shift_y, shift_x = torch.meshgrid(shift_y, shift_x, indexing='ij') 
        anchor_point = torch.stack([shift_x, shift_y], axis=-1).to(torch.float)
        
        anchor_points.append(anchor_point.reshape([-1, 2]))
        stride_tensor.append(torch.full((h * w, 1), stride, dtype=torch.float, device=device))

    anchor_points = torch.cat(anchor_points)
    stride_tensor = torch.cat(stride_tensor)
    return anchor_points, stride_tensor



from torchvision.ops import nms    
def decode_yolov6_exported(outs, anchor_points, stride_tensor, num_classes=80, conf_thresh=0.5, iou_thresh=0.5):
    """
    YOLOv6 export=True 모드로 얻은 출력( (1,84,H,W)*3 )을 디코딩하는 예시 함수.
    
    Parameters:
        outs (tuple[torch.Tensor]): 모델의 export=True 모드 출력
          예: [
              (1,84,80,80),
              (1,84,40,40),
              (1,84,20,20)
          ]
        anchor_points (torch.Tensor): (N, 2) 앵커 포인트 (generate_anchors로부터)
        stride_tensor (torch.Tensor): (N, 1) 각 포인트별 stride 정보
        num_classes (int): 클래스 개수 (기본 80)
        conf_thresh (float): confidence threshold
        iou_thresh (float): NMS IoU threshold

    Returns:
        boxes (torch.Tensor): NMS 후 바운딩 박스 [N,4] (x1,y1,x2,y2)
        scores (torch.Tensor): NMS 후 confidence score [N]
        class_ids (torch.Tensor): NMS 후 클래스 인덱스 [N]
    """
    
    
    preds = []
    for out in outs:
        preds.append(out)

    preds = torch.cat(preds, dim=0)  # (N,84)
    # print(f"preds.shape: {preds.shape}, stride_tensor {stride_tensor.shape}, anchor_points {anchor_points.shape}")
    

    # 클래스 스코어와 박스 분리
    cls_scores = preds[:, :num_classes]   # (N,80)
    box_preds  = preds[:, num_classes:]   # (N,4) -> (cx, cy, w, h)
    

    # 가장 높은 클래스 스코어 추출
    conf, class_ids = torch.max(cls_scores, dim=1)  # (N,), (N,)

    # conf_thresh 이상인 것만 필터링
    mask = conf > conf_thresh
    box_preds = box_preds[mask]
    # print(f"conf {conf}, mask sum :{mask.sum()} {mask}, box_preds {box_preds}")
    conf = conf[mask]
    class_ids = class_ids[mask]
    anchor_points = anchor_points[mask]
    stride = stride_tensor[mask]

    if box_preds.numel() == 0:
        return torch.empty((0,4)), torch.empty((0,)), torch.empty((0,), dtype=torch.long)

    # box_preds는 (x1, y1, x2, y2) 형식
    # anchor_points는 (x_anchor, y_anchor)
    # 실제 이미지 상의 좌표로 변환:
    x1 = (anchor_points[:,0] - box_preds[:,0]) * stride[:,0]
    y1 = (anchor_points[:,1] - box_preds[:,1]) * stride[:,0]
    x2 = (anchor_points[:,0] + box_preds[:,2]) * stride[:,0]
    y2 = (anchor_points[:,1] + box_preds[:,3]) * stride[:,0]
    

    boxes = torch.stack([x1, y1, x2, y2], dim=-1)
    
    # cx = (x1 + x2) / 2
    # cy = (y1 + y2) / 2
    # w = x2 - x1
    # h = y2 - y1
    # boxes = torch.stack([cx, cy, w, h], dim=-1)
    

    # NMS 적용 (클래스별 NMS)
    final_boxes = []
    final_scores = []
    final_class_ids = []
    
    unique_classes = torch.unique(class_ids)
    for cls in unique_classes:
        cls_mask = class_ids == cls
        cls_boxes = boxes[cls_mask]
        cls_scores_conf = conf[cls_mask]

        keep = nms(cls_boxes, cls_scores_conf, iou_thresh)
        # keep = torch.arange(cls_boxes.size(0), device=boxes.device) 
        final_boxes.append(cls_boxes[keep])
        final_scores.append(cls_scores_conf[keep])
        final_class_ids.append(torch.full((keep.size(0),), cls, dtype=torch.long, device=boxes.device))

    if len(final_boxes) > 0:
        final_boxes = torch.cat(final_boxes, dim=0)
        final_scores = torch.cat(final_scores, dim=0)
        final_class_ids = torch.cat(final_class_ids, dim=0)
    else:
        # 검출 결과 없음
        final_boxes = torch.empty((0,4))
        final_scores = torch.empty((0,))
        final_class_ids = torch.empty((0,), dtype=torch.long)

    return final_boxes, final_scores, final_class_ids