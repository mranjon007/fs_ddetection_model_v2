from .config import HOME
import os
import os.path
from glob import glob
import sys
import torch
import torch.utils.data as data
import torchvision.transforms as transforms
import cv2
import numpy as np

if sys.version_info[0] == 2:
    import xml.etree.cElementTree as ET
else:
    import xml.etree.ElementTree as ET
#wider 최상위 폴더
WIDER_ROOT = "D:/gbk/venv/datasets/wider/"

#cls 2개
WIDER_CLASSES = ['Face', 'Face_mask']
    
class WIDERDetection(data.Dataset):
    def __init__(self, root, size=300, transform=None, target_transform=None, learning_objective='TRAIN',
                 dataset_name='wider'):
        self.transform = transform
        self.target_transform = target_transform
        self.learning_objective = learning_objective
        self.root = root
        self.size = size
        self.label_paths = []
        self.img_path_list = []
        self.label_path_list = []
        self.name = dataset_name
        self.set_datasets()

    def set_datasets(self):
        if self.learning_objective in ['TRAIN', 'TEST', 'VAL']:
            if self.learning_objective == 'TEST':
                self.learning_objective = 'WIDER_val/*'
            elif self.learning_objective == 'TRAIN':
                self.learning_objective = 'WIDER_train/*'
            else:
                self.learning_objective = 'WIDER_val/*'
        else:
            raise Exception(self.learning_objective, " dataset mode is not defined")
        
        for depth_ in range(3):
            str_all = '*/'
            for de in range(depth_):
                str_all += '*/'
            
            label_src = os.path.join(self.root, self.learning_objective, str_all, '*.xml').replace('\\','/').replace(' ', '').replace('\n', '')
            # print('label_src:', label_src  )
            self.label_paths += sorted(glob(label_src))
        
        print('image count3 : ', len(self.label_paths))


        if len(self.label_paths) < 1:
            raise Exception("label_paths is None")

        for label_path in self.label_paths:
            label_path = label_path.replace('\\','/')
            self.label_path_list.append(label_path)
            self.make_img_path(label_path)

    def make_img_path(self, label_path):
        img_path = label_path.replace('xml', 'jpg')

        if os.path.isfile(img_path):
            self.img_path_list.append(img_path)
        else:
            img_path = label_path.replace('xml', 'png')
            if os.path.isfile(img_path):
                self.img_path_list.append(img_path)
            else:
                img_path = label_path.replace('xml', 'jpeg')
                if os.path.isfile(img_path):
                    self.img_path_list.append(img_path)
                else:
                    raise Exception("img_paths is None")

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

        tree = ET.parse(label_path)
        root = tree.getroot()

        for child_1st in root:
            cls_flag = bbox_flag = False
            
            if child_1st.tag == 'Object':
                # txt_points = []
                # txt_point_coordinates = []
            
                for child_2nd in child_1st:
                    if child_2nd.tag == 'Class':
                        obj_cls = float(child_2nd.text)
                        cls_flag = True
                    
                    if child_2nd.tag == 'Bbox':
                        bbox_flag = True
                        #cx, cy, w, h
                        obj_cx = float(child_2nd[0].text)
                        obj_cy = float(child_2nd[1].text)
                        obj_w = float(child_2nd[2].text)
                        obj_h = float(child_2nd[3].text)
                
                if cls_flag & bbox_flag:
                    min_x, min_y, max_x, max_y, label_cls = self.restore_point([obj_cx, obj_cy, obj_w, obj_h, obj_cls], img.shape[1], img.shape[0])

                    boxes.append([min_x, min_y, max_x, max_y])
                    # wider는 클래스 0번부터 -1 안해도됨
                    # cls = int(label_cls) - 1
                    cls = int(label_cls)
                    if cls < 0:
                        cls = 0
                    
                    clses.append(cls)

        return img, np.array(boxes), np.array(clses)

    def __len__(self):
        return len(self.label_path_list)

    def __getitem__(self, index):
        image, boxes, clses = self.load_img_label(self.img_path_list[index], self.label_path_list[index])
        # print('labels : ', boxes, clses)

        if self.target_transform:
            if len(boxes) <1:
                boxes = np.zeros([1, 4])
                clses = np.array([-1])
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
            if len(boxes) <1:
                boxes = np.zeros([1, 4])
                clses = np.array([-1])
                
            image, boxes, clses = self.transform(image, boxes, clses)
            image = image[:, :, (2, 1, 0)]
            if np.array(boxes).shape[0] != np.array(clses).shape[0]:
                print('##################', np.array(boxes).ndim, np.array(clses).ndim)
                print(np.array(boxes), np.array(clses))
            target = np.hstack((boxes, np.expand_dims(clses, axis=1)))
            
            # image = labels = None

        return torch.from_numpy(image).permute(2, 0, 1), np.array(target)