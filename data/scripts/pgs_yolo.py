import os, sys
import os.path as osp

sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))

from data.scripts.config import HOME
from glob import glob
import sys
import torch
import torch.utils.data as data
import torchvision.transforms as transforms
import cv2
import numpy as np


# change dirs 
# PGS_ROOT = "/workspace/ultralytics_yolov8/datasets/cocodatasets/" # fssv3
PGS_ROOT = [
            # "/home/work/.datasets01/object_det/cocodatasets/",
            # "/home/work/.datasets01/object_det/pgs_dataset/205522_imgtxt_annotated_jyb/",
            # "/home/work/.datasets01/object_det/pgs_dataset/211000_imgtxt_annotated_lhs/",
            # "/home/work/.datasets01/object_det/pgs_dataset/204000_imgtxt_annotated_lhs/",
            # "/home/work/.datasets01/object_det/pgs_dataset/201000_imgtxt_annotated_jyb/",
            # "/home/work/.datasets01/object_det/pgs_dataset/210000_imgtxt_annotated_khd/",
            # "/home/work/.datasets01/object_det/pgs_dataset/203000_imgtxt_annotated_ksh/", 
            # "D:\\004_dataset\\18_finetree\\InnovationLab_B3",
            # "/home/apetech2/Datasets/obj_detection_aicam/aicam_added/images_label_from_bdd100k_with_car_license_plate",
            
            
            
            # "/datasets/antkr/obj_detection_aicam/aicam_added/crowdhuman_2318_person_dataset_for_lpr",
            # "/datasets/antkr/obj_detection_aicam/aicam_added/images_labels_from_coco_with_car_license_plate_person",
            # "/datasets/antkr/obj_detection_aicam/aicam_added/images_label_from_bdd100k_with_car_license_plate",
            # "/datasets/antkr/obj_detection_aicam/aicam_added/aihub_cctv_car/cvat/jyb_117_license_annotated",
            # "/datasets/antkr/obj_detection_aicam/aicam_added/aihub_cctv_car/cvat/khd_crop",
            # "/datasets/antkr/obj_detection_aicam/aicam_added/aihub_cctv_car/cvat/mithun_1_1000",
            # "/datasets/antkr/obj_detection_aicam/aicam_added/aihub_cctv_car/cvat/khd/car_full_img_labeling_147/images/train/obj_train_data",
            # "/datasets/antkr/obj_detection_aicam/aicam_added/aihub_cctv_car/cvat/khd/250410_khd_afternoon",
            # "/datasets/antkr/obj_detection_aicam/aicam_added/aihub_cctv_car/cvat/mb_dataset_3_part_01_0_50",
            # "/datasets/antkr/obj_detection_aicam/flame_dataset/roboflow_fire_detection",
            # "/datasets/antkr/obj_detection_aicam/flame_dataset/250523_flame_smoke",
            # "/datasets/antkr/obj_detection_aicam/flame_dataset/D_Fire_filtered_v2_reproc",
            # "/datasets/antkr/obj_detection_aicam/flame_dataset/vlc_sample",
            
            
            ###### nipa #########
            "/home/work/.datasets01/datasets/antkr/obj_detection_aicam/aicam_added/crowdhuman_2318_person_dataset_for_lpr",
            "/home/work/.datasets01/datasets/antkr/obj_detection_aicam/aicam_added/images_labels_from_coco_with_car_license_plate_person",
            "/home/work/.datasets01/datasets/antkr/obj_detection_aicam/aicam_added/images_label_from_bdd100k_with_car_license_plate",
            "/home/work/.datasets01/datasets/antkr/obj_detection_aicam/aicam_added/aihub_cctv_car/cvat/jyb_117_license_annotated",
            "/home/work/.datasets01/datasets/antkr/obj_detection_aicam/aicam_added/aihub_cctv_car/cvat/khd_crop",
            "/home/work/.datasets01/datasets/antkr/obj_detection_aicam/aicam_added/aihub_cctv_car/cvat/mithun_1_1000",
            "/home/work/.datasets01/datasets/antkr/obj_detection_aicam/aicam_added/aihub_cctv_car/cvat/khd/car_full_img_labeling_147/images/train/obj_train_data",
            "/home/work/.datasets01/datasets/antkr/obj_detection_aicam/aicam_added/aihub_cctv_car/cvat/khd/250410_khd_afternoon",
            "/home/work/.datasets01/datasets/antkr/obj_detection_aicam/aicam_added/aihub_cctv_car/cvat/mb_dataset_3_part_01_0_50",
            "/home/work/.datasets01/datasets/antkr/obj_detection_aicam/flame_dataset/roboflow_fire_detection_reproc",
            "/home/work/.datasets01/datasets/antkr/obj_detection_aicam/flame_dataset/250523_flame_smoke",
            "/home/work/.datasets01/datasets/antkr/obj_detection_aicam/flame_dataset/D_Fire_filtered_v2_reproc",
            "/home/work/.datasets01/datasets/antkr/obj_detection_aicam/flame_dataset/vlc_sample",
            ###### nipa #########
            
            
            ]
PGS_ROOT_EVAL = [
            #"/home/apetech2/Datasets/obj_detection_aicam/flame_dataset/fire_evaludata",
            # "/home/apetech2/Datasets/obj_detection_aicam/flame_dataset/aihub_58data_flame/outdoor_day/0002",
            # "/workspace/ultralytics_yolov8/datasets/pgs_dataset/203000_imgtxt_annotated_ksh",
            # "/home/apetech2/sub_drive/dataset/obj_detection/pgs_dataset/20241108_evaluate_labeling/", 
            # "/Users/jeong-yeobin_1/Datasets/finetree/yuv/gray", 
            # "/Users/jeong-yeobin_1/Datasets/finetree/od_dataset/20241108_evaluate_labeling/", 
            # "/home/work/.datasets01/object_det/pgs_dataset/20241108_evaluate_labeling/", 
            # "/home/apetech2/Datasets/obj_detection_aicam/aicam_added/images_label_from_bdd100k_with_car_license_plate",
            # "/home/apetech2/Datasets/obj_detection_aicam/pgs_dataset/205522_imgtxt_annotated_jyb",
            #"/home/apetech2/Datasets/obj_detection_aicam/pgs_dataset/20241108_evaluate_labeling/",
            # "/home/apetech2/Datasets/obj_detection_aicam/aicam_added/aihub_cctv_car/cvat/jyb_117_license_annotated",
            # "/home/apetech2/sub_drive/dataset/obj_detection/aicam_added/vlc-record-2025-04-04-16h13m59s-rtsp___210_imgtxt"
            # "D:\\004_dataset\\18_finetree\\20241108_evaluate\\labeling",
            # "/datasets/antkr/obj_detection_aicam/flame_dataset/fire_evaludata",
            # "/datasets/antkr/obj_detection_aicam/flame_dataset/250523_flame_smoke",
            # "/datasets/antkr/obj_detection_aicam/flame_dataset/indoor_flame_detection_dataset/final_dataset",
            # "/datasets/antkr/obj_detection_aicam/flame_dataset/D_Fire_filtered",
            # "/datasets/antkr/obj_detection_aicam/garbage_data_for_test/train_data_check",
            
            #########  nipa   ##############
            # "/home/work/.datasets01/datasets/obj_detection_aicam/pgs_dataset/20241108_evaluate_labeling", 
            # "/home/work/.datasets01/datasets/obj_detection_aicam/flame_dataset/fire_evaludata_reproc",
            "/home/work/.datasets01/datasets/obj_detection_aicam/flame_dataset_origin/vlc_sample_evalue",
            # "/home/work/.datasets01/datasets/obj_detection_aicam/flame_dataset_origin/somke_our_evalue",
            ]
if 0: #coco case
    PGS_CLASSES = ('person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light', 
            'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 
            'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 
            'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 
            'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 
            'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 
            'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 
            'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 
            'hair drier', 'toothbrush')
    import random
    PGS_COLORS = {i:[random.randint(0, 255) for _ in range(3)] for i,name in enumerate(PGS_CLASSES)}
else:
    PGS_CLASSES = (  # always index 0
        'person', 'vehicle', 'motor', 'license_plate', 'flame', 'smoke'
    )
    PGS_COLORS = [(0, 255, 0), (0, 0, 255), (255, 0, 0), (0, 255, 255), (255, 255, 255),(255, 0, 255),]

class PGSAnnotationTransform(object):
    pass

class PGSDetection(data.Dataset):
    # def __init__(self, img_paths, label_paths, size=300, transform=None):
    def __init__(self, root, size=640, transform=None, target_transform=None, dataset_name='pgs_yolo'):
        self.transform = transform
        self.target_transform = target_transform
    
        self.root = root
        
        self.img_w = size
        self.img_h = size
        self.img_path_list = []
        self.label_path_list = []
        self.name = dataset_name
        self.set_datasets()

    def set_datasets(self):
        for _dir in self.root:
            train_labels_src = osp.join(_dir, '*.txt')
            print('train_labels_src: ', train_labels_src)
            train_labels_src = train_labels_src.replace('\\', '/')
            label_paths = sorted(glob(train_labels_src))
            
            if len(label_paths) < 1:
                raise Exception("label_paths is None")

            for label_path in label_paths:
                img_path = self.make_img_path(label_path)
                if os.path.isfile(img_path):
                    
                    self.label_path_list.append(label_path)
                    self.img_path_list.append(img_path)
                else:
                    print(f"img_path: {img_path} is not exist")
                    raise Exception("img_paths is None")
        print(f" ##### len of img_path_list [{len(self.img_path_list)}] #####")

    def make_img_path(self, label_path):
        img_path = label_path.replace('.txt', '.png')
        if not os.path.isfile(img_path):
            img_path = label_path.replace('.txt', '.jpg')
        print('img_path: ', img_path)
        return img_path

       
        

    def restore_point(self, info, img_width, img_height):
        cp_x, cp_y, rect_w, rect_h, cls = info

        if rect_w < 0:
            rect_w *= -1.0
        if rect_h < 0:
            rect_h *= -1.0

        min_x = (cp_x - (rect_w / 2.0))
        min_y = (cp_y - (rect_h / 2.0))
        max_x = (cp_x + (rect_w / 2.0))
        max_y = (cp_y + (rect_h / 2.0))

        return min_x, min_y, max_x, max_y, cls

    def load_img_label(self, img_path, label_path):
        img = cv2.imread(img_path)
        
        clses = []
        boxes = []
        # labels = []
        
        # print(label_path)
        with open(label_path, 'r', encoding="UTF-8") as f:
            lines = f.readlines()
            
            
            for it_line, line in enumerate(lines):
                line = line.split(' ')
                if len(line) != 5:
                    continue
                cls, cp_x, cp_y, w, h = map(float, line)
                cls = int(cls)
                label_info = [cp_x, cp_y, w, h, cls]

                min_x, min_y, max_x, max_y, label_cls = self.restore_point(label_info, img.shape[1], img.shape[0])

                # labels.append([min_x, min_y, max_x, max_y, float(label_cls)])
                boxes.append([min_x, min_y, max_x, max_y])
                # cls = int(label_cls) -1
                cls = int(label_cls)
                
                # if cls < 0:
                    # cls = 0
                clses.append(cls)
                # clses.append(500)

        return img, np.array(boxes), np.array(clses)

    #         return img, np.array(boxes).reshape((-1, 4)), np.array(clses).reshape(-1)

    def __len__(self):
        return len(self.img_path_list)

    def __getitem__(self, index):
        
        # image, boxes, clses = self.load_img_label(self.img_path_list[index], self.label_path_list[index])
        while True:
            image, boxes, clses = self.load_img_label(self.img_path_list[index], self.label_path_list[index])

            # 바운딩 박스가 없는 경우, 다음 인덱스로
            # if boxes is None or len(boxes) == 0:
            #     index = (index + 1) % len(self.img_path_list)
            #     continue
            
            break
        
       
        if self.target_transform:
            h, w, c = image.shape
            
            boxes = boxes.reshape([-1, 4])
            clses = clses.reshape([-1, 1])

            boxes[:, 0] = boxes[:, 0] * w
            boxes[:, 1] = boxes[:, 1] * h
            boxes[:, 2] = boxes[:, 2] * w
            boxes[:, 3] = boxes[:, 3] * h
            target = np.concatenate([boxes, clses], axis=1)
            
            # print('##### ', target)
            return image, target.tolist()

        if self.transform:
            try:
                image, boxes, clses = self.transform(image, boxes, clses)
                image = image[:, :, (2, 1, 0)]
                target = np.hstack((boxes, np.expand_dims(clses, axis=1)))
                # print('after transform : ', labels, )
                # image = labels = None
            except Exception as e:
                print(f"Error: {e}, self.img_path_list[index]: {self.img_path_list[index]}")
                return None
                

        return torch.from_numpy(image).permute(2, 0, 1), np.array(target)
    
def test_evaluate_dataset():
    dataset = PGSDetection(PGS_ROOT, target_transform=True)
    print(f"len of dataset: {len(dataset)}")
    it_dataset = iter(dataset)
        
    import cv2
    # print(f"img shape: {img.shape}, target shape: {target}")
    for it_sample in range(len(dataset)):
        img, target = next(it_dataset)
        print(f"img_shape {img.shape} len of target: {it_sample}, {len(target)}")
        for obj in target:
            # print(f"obj: {obj}")
            x1, y1, x2, y2, cls = obj
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            
            cls_name = PGS_CLASSES[int(cls+1)]
            
            img = cv2.putText(img, cls_name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)
            img = cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        cv2.imshow("img", img)
        cv2.waitKey(0)
    cv2.destroyAllWindows()
    
def test_train_dataset():
    from data.scripts.config import MEANS, fspgs_cfg
    from utils.augmentations import SSDAugmentation
    
    dataset = PGSDetection(PGS_ROOT_EVAL, transform=SSDAugmentation(fspgs_cfg['min_dim'], MEANS))
    print(f"len of dataset: {len(dataset)}")
    it_dataset = iter(dataset)
    dim = fspgs_cfg['min_dim']
    import cv2
    # print(f"img shape: {img.shape}, target shape: {target}")
    for it_sample in range(len(dataset)):
        img, target = next(it_dataset)
        img= img.numpy().transpose([1, 2, 0]).copy() *255
        img = img[:,:,::-1].copy()
        print(f"img_shape {img.shape} len of target: {it_sample}, {len(target)}")
        for obj in target:
            print(f"obj: {obj}")
            x1, y1, x2, y2, cls = obj
            # x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            
            x1= int(x1*dim); y1= int(y1*dim); x2= int(x2*dim); y2= int(y2*dim)
            cls_name = PGS_CLASSES[int(cls+1)]
            print(f"x1, y1, x2, y2, cls_name: {x1}, {y1}, {x2}, {y2}, {cls_name}")
            img = cv2.putText(img, cls_name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (36, 255, 12), 1)
            img = cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 1)
        
        
        cv2.imwrite(f"eval/train_{it_sample}.jpg", img)
        # cv2.imshow("img", img)
        # cv2.waitKey(0)
    # cv2.destroyAllWindows()

if __name__ == '__main__':
    test_train_dataset()