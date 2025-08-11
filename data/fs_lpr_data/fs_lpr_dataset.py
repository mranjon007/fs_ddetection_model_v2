import os, sys
sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import unicodedata
from glob import glob
import cv2
import random
from fs_lpr_data.fs_augmentation import LPRAugmentation
from torch.utils.data import DataLoader

# LPR class dictionary (same as before)
lpr_class_dict = {
    "0": 1, "1": 2, "2": 3, "3": 4, "4": 5, "5": 6, "6": 7, "7": 8, "8": 9, "9": 10,
    "가": 11, "나": 12, "다": 13, "라": 14, "마": 15, "거": 16, "너": 17, "더": 18, "러": 19, "머": 20, 
    "고": 21, "노": 22, "도": 23, "로": 24, "모": 25, "구": 26, "누": 27, "두": 28, "루": 29, "무": 30,
    "버": 31, "서": 32, "어": 33, "저": 34, "보": 35, "소": 36, "오": 37, "조": 38, "부": 39, "수": 40,
    "우": 41, "주": 42, "허": 43, "하": 44, "호": 45, "아": 46, "바": 47, "사": 48, "자": 49,
    "서울": 50, "부산": 51, "대구": 52, "인천": 53, "광주": 54, "대전": 55, "울산": 56, "경기": 57, "강원": 58,
    "충북": 59, "충남": 60, "전북": 61, "전남": 62, "경북": 63, "경남": 64, "제주": 65,
    "외교": 66, "영사": 67, "준외": 68, "준영": 69, "국기": 70, "협정": 71, "대표": 72, 
    "배": 73,
}

lpr_class_reverse_dict = {v: k for k, v in lpr_class_dict.items()}

def parse_filename_to_classes(filename, lpr_class, max_length=10):
    import unicodedata

    
    if '.' in filename:
        filename = filename[:filename.rfind('.')]
    
    if '-' in filename:
        filename = filename[:filename.rfind('-')]
        
    if '_' in filename:
        filename = filename[:filename.rfind('_')]
    plate = filename

    
    plate = unicodedata.normalize('NFC', plate)

    
    class_strings = sorted(lpr_class.keys(), key=len, reverse=True)

    result = []
    i = 0
    while i < len(plate) and len(result) < max_length:
        matched = False
        for cls in class_strings:
            if plate.startswith(cls, i):
                result.append(lpr_class[cls])
                i += len(cls)
                matched = True
                break
        if not matched:
            # print(f"Skipping filename '{filename}': Unknown character '{plate[i]}' at position {i}")
            return None  # 또는 원하는 다른 값을 반환
    
    if len(result) < max_length:
        result.extend([0] * (max_length - len(result)))  # Pad with 0s

    return result

def letterbox(image, target_size=(224, 224)):
    # 타겟 사이즈
    target_w, target_h = target_size
    
    # 원본 이미지 크기
    w, h = image.size
    
    # 비율 계산
    scale = min(target_w / w, target_h / h)
    
    # 새로운 크기 계산 (aspect ratio 유지)
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    # 이미지 리사이즈
    resized_image = image.resize((new_w, new_h), Image.BILINEAR)
    
    # 배경이 될 검정 이미지(또는 다른 색)
    # letterboxed_image = Image.new("RGB", (target_w, target_h), color=(0,0,0))
    letterboxed_image = Image.new("L", (target_w, target_h), color=0)
    
    # 중앙에 붙여넣기
    paste_x = (target_w - new_w) // 2
    paste_y = (target_h - new_h) // 2
    letterboxed_image.paste(resized_image, (paste_x, paste_y))
    
    return letterboxed_image


def resize_and_normalize(image, size=(224, 224)):
    # Resize image
    # image = image.resize(size, Image.BILINEAR)
    image = letterbox(image, size)
    
    # Convert image to numpy array and normalize
    image_np = np.array(image).astype(np.float32) / 255.0
    # image_np = np.array(image).astype(np.float32)
    # print(f"image_np.shape {image_np.shape}")
    image_np = image_np[..., np.newaxis]
    
    # Normalize by mean and std for each channel (RGB)
    # for i in range(3):
        # image_np[:, :, i] = (image_np[:, :, i] - mean[i]) / std[i]
    
    # Convert numpy array to tensor (C, H, W)
    image_np = np.transpose(image_np, (2, 0, 1))
    
    # Convert to tensor
    image_tensor = torch.tensor(image_np, dtype=torch.float32)
    
    
    
    return image_tensor

# Custom Dataset class for License Plate Recognition
class LPRDataset(Dataset):
    def __init__(self, img_dirs, lpr_class_dict, transform = None):
        # self.img_dirs = img_dirs
        # print(f"!!! img_dirs {img_dirs}")
        self.img_filenames = []
        all_file_names = []
        for img_dir in img_dirs:
            glob_path = os.path.join(img_dir, '*.jpg')
            # print(f"!!! glob_path {glob_path}")
            all_file_names += glob(glob_path)
            glob_path = os.path.join(img_dir, '*.png')
            # print(f"!!! glob_path {glob_path}")
            all_file_names += glob(glob_path)
        # print(f"@@@ all_file_names len {len(all_file_names)}")
        for filename in all_file_names:
            # print(f"!!! img_paths {filename}")
            img_name = os.path.basename(filename)
            label = parse_filename_to_classes(img_name, lpr_class_dict)
            if label is not None:
                self.img_filenames.append((filename, label))
            else:
                # 매칭되지 않는 파일은 건너뜁니다.
                pass
        self.lpr_class_dict = lpr_class_dict
        
        print(f"Found {len(self.img_filenames)} images in {len(img_dirs)} directories")
        # print(f"filenames {self.img_filenames}")
        # self.train_or_test = train_or_test
        self.transform = transform
        
        

    def __len__(self):
        return len(self.img_filenames)

    def __getitem__(self, idx):
        img_path = self.img_filenames[idx][0]
        label = self.img_filenames[idx][1]
        
        image = Image.open(img_path).convert("L")
        
        image = resize_and_normalize(image)
        # print(f"image.shape {image.shape}")
        
        
        if self.transform:
            image = self.transform(image)

        label_tensor = torch.tensor(label, dtype=torch.long)
        
        return image, label_tensor

def get_dataloader(data_train_dirs, data_test_dirs, batch_size=64, local_rank=-1, world_size=1, num_workers=4):
    # Example DataLoader creation
    from torch.utils.data import DataLoader
    
    train_transform = LPRAugmentation()
    lpr_train_dataset = LPRDataset(data_train_dirs, lpr_class_dict, transform=train_transform)
    # lpr_train_dataset = LPRDataset(data_train_dirs, lpr_class_dict)
    lpr_test_dataset = LPRDataset(data_test_dirs, lpr_class_dict)
    
    if local_rank != -1:
        from torch.utils.data.distributed import DistributedSampler
        # world_size = torch.distributed.get_world_size()
        train_sampler = DistributedSampler(lpr_train_dataset, num_replicas=world_size, rank=local_rank, shuffle=True)
        val_sampler   = DistributedSampler(lpr_test_dataset,   num_replicas=world_size, rank=local_rank, shuffle=False)
        train_loader = DataLoader(lpr_train_dataset, batch_size=batch_size, sampler=train_sampler, num_workers=num_workers)
        test_loader = DataLoader(lpr_test_dataset, batch_size=batch_size, sampler=val_sampler, num_workers=num_workers)
    else :
        train_loader = DataLoader(lpr_train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(lpr_test_dataset, batch_size=batch_size, shuffle=False)
        
    return train_loader, test_loader

if __name__ == '__main__':
    import cv2
    # data_dirs = ['/workspace/datasets/ocr_plate', '/workspace/datasets/ocr_plate_our']
    # data_dirs = 
    # data_train_dirs = ['/Users/jeong-yeobin_1/Datasets/numplates/test/', ]
    # data_test_dirs = ['/Users/jeong-yeobin_1/Datasets/numplates/test/', ]
    # data_train_dirs = ['/Volumes/ED/dataset/finetree/our/20241022_lpr_data/crop/khd/', ]
    # data_test_dirs = ['/Volumes/ED/dataset/finetree/our/20241022_lpr_data/crop/khd/', ]
    
    data_train_dirs = [
                        # '/home/work/.datasets01/num_plate/plate_ocr', 
                        # '/home/work/.datasets01/num_plate/after_naming',
                 '/home/apetech2/sub_drive/dataset/num_plate/train_lpr_dataset/finetree_20241022_lpr_data/khd',
                #  '/home/work/.datasets01/num_plate/finetree_20241022_lpr_data/ksh_modify'
                ]
    # data_test_dirs = ['/home/work/.datasets01/num_plate/ocr_evaluate',]
    data_test_dirs = ['/home/apetech2/sub_drive/dataset/num_plate/train_lpr_dataset/finetree_20241022_lpr_data/khd',
                      ]
    
    train_transform = LPRAugmentation()
    
    
    lpr_train_dataset = LPRDataset(data_train_dirs, lpr_class_dict, transform=train_transform)
    # lpr_train_dataset = LPRDataset(data_train_dirs, lpr_class_dict)
    lpr_test_dataset = LPRDataset(data_test_dirs, lpr_class_dict)

    # Example DataLoader creation
    from torch.utils.data import DataLoader
    
    train_loader = DataLoader(lpr_train_dataset, batch_size=2, shuffle=True)
    test_loader = DataLoader(lpr_test_dataset, batch_size=2, shuffle=False)

    
    mean=[0.485, 0.456, 0.406]; std=[0.229, 0.224, 0.225]
    class_len = 10
    for it_batch, (images, labels) in enumerate(train_loader):
        print(f'img shape {images.shape}, labels shape {labels.shape}')
        print(f'img max {torch.max(images)}, img min {torch.min(images)}')
        
        image_np = images.cpu().numpy().transpose((0, 2, 3, 1))
        # image_np = (image_np * std + mean) * 255
        image_np *= 255
        image_np = image_np.astype(np.uint8)
        
        print(f'labels.shape: {labels.shape}')
        labels = labels.reshape(-1, class_len)
        
        for it_sample, lb in enumerate(labels):
            numplate = ''
            for char_plate in lb:
                char_plate = char_plate.item()
                if char_plate != 0:
                    print(lpr_class_reverse_dict[char_plate], end='')
                    numplate += lpr_class_reverse_dict[char_plate]
            print('---->', end='')
                        
            
            print()
            # cv2.imshow('Image', image_np[it_sample])
            result_dir = './sample_datas/'
            os.makedirs(result_dir, exist_ok=True)
            savefname = f'{it_batch}_{it_sample}_{numplate}.jpg'
            savefname = os.path.join(result_dir, savefname)
            cv2.imwrite(savefname, image_np[it_sample])
            # wait_key = cv2.waitKey(0)
            
            # if wait_key == 27:  # ESC key
                # break
        if it_batch > 10:
            break
        
        
        
        