import os, sys
sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))
from glob import glob
import xml.etree.ElementTree as ET

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
import cv2
import matplotlib.pyplot as plt

# We'll import LaneAugmentation, but we won't use it in the dataset constructor
# so we can manually show side-by-side images. 
from fs_lane_data.lane_augmentation import LaneAugmentation
import platform

if platform.system() == 'Windows':  
    os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
else:  
    pass

def parse_lane_xml(xml_file):
    """
    Parse the XML file of a single image to extract lane coordinates.
    Returns:
        lanes: list of lanes, each lane is a list of (x, y) floats.
    """
    lanes = []
    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()

        
        # The XML structure is <Document><Line id="..."><Point>...</Point>...</Line></Document>
        for line in root.findall('Line'):
            lane_points = []
            for point in line.findall('Point'):
                x = float(point.find('X').text)
                y = float(point.find('Y').text)
                lane_points.append([x, y])
            lane_points.sort(key=lambda p: p[1]) # sort by y
            lanes.append(lane_points)
    except Exception as e:
        print(f"Error parsing {xml_file}: {e}")

    return lanes


class LaneClusterDataset(Dataset):
    def __init__(self, image_dirs, size=(480, 480), grid_sizes=[[60,60],[30,30],[15,15]], transform=None):
        """
        Args:
            image_dirs: list of folders containing .jpg and .xml
            transform:  optional transform to be applied on a sample (img, lanes)
                       (We'll set this to None so we can do augmentation manually)
        """
        self.size = size
        self.grid_sizes = grid_sizes
        self.image_paths = []
        self.xml_paths = []
        for d in image_dirs:
            # self.image_paths += glob(os.path.join(d, '*.jpg'))
            self.xml_paths += glob(os.path.join(d, '*.xml'))
        
        for xml_path in self.xml_paths:
            jpg_path = xml_path.replace('.xml', '.jpg')
            if os.path.exists(jpg_path):
                self.image_paths.append(jpg_path)
            else:
                png_path = xml_path.replace('.xml', '.png')
                if os.path.exists(png_path):
                    self.image_paths.append(png_path)
                else:
                    self.xml_paths.remove(xml_path)
                    print(f"Warning: No corresponding .jpg file for {xml_path}")
        
        self.transform = transform  # We'll ignore for now

    def __len__(self):
        return len(self.image_paths)
    
    def push_to_points(self, target_map, midx, midy, row, col, cell_w, cell_h):
        

        # (3) 이 셀에 이미 몇 개가 들어있는지 확인
        #     첫 슬롯: (..., ..., presence1)
        #     두 번째 슬롯: (..., ..., presence2)
        p1 = target_map[row, col, 2]  # presence1
        p2 = target_map[row, col, 5]  # presence2

        if p1 < 0.5:
            # 첫 슬롯이 비어 있음
            target_map[row, col, 0] = midx
            target_map[row, col, 1] = dy_norm
            target_map[row, col, 2] = 1.0 # class of lane
        elif p2 < 0.5:
            # 두 번째 슬롯이 비어 있음

            if dy_norm < target_map[row, col, 1]:
                target_map[row, col, 3] = target_map[row, col, 0]
                target_map[row, col, 4] = target_map[row, col, 1]
                target_map[row, col, 5] = target_map[row, col, 2]
                target_map[row, col, 0] = dx_norm
                target_map[row, col, 1] = dy_norm
                target_map[row, col, 2] = 1.0
            else:
                target_map[row, col, 3] = dx_norm
                target_map[row, col, 4] = dy_norm
                target_map[row, col, 5] = 1.0
        else:
            # 이미 2개가 차 있으면 무시 (또는 overwrite 가능)
            pass
        
    def calculate_gradient_bias(self, x1, y1, x2, y2):
        gradient = (y2 - y1) / (x2 - x1 + 1e-6)
        bias = y1 - gradient * x1
        return gradient, bias

    def get_grid_cell(self, x, y, cell_w, cell_h, gw, gh):

        col = int(x // cell_w)
        row = int(y // cell_h)
        return row, col

    def compute_end_point(self, start_x, start_y, gradient, bias, row, cell_h, cell_w, col, x2, y2, gw, gh):
        
        if y2 <= (row + 1) * cell_h:
            end_x, end_y = x2, y2
        else:
            end_y = (row + 1) * cell_h
            end_x = (end_y - bias) / (gradient + 1e-6)

            if end_x >= (col + 1) * cell_w:
                end_x = (col + 1) * cell_w + 1
                end_y = gradient * end_x + bias
            elif end_x < col * cell_w:
                end_x = col * cell_w - 1
                end_y = gradient * end_x + bias

        return end_x, end_y

    def compute_midpoint(self, x1, x2, y1, y2):
        midx = (x1 + x2) / 2.0
        midy = (y1 + y2) / 2.0
        return midx, midy
        
    
    def generate_multi_grid_target(self, lanes):
        targets_list = []
        # (1) 각 grid_size에 대해 반복
        for (gw, gh) in self.grid_sizes:
            # shape = (gh, gw, 6)
            # 채널 분할: [0]=dx1, [1]=dy1, [2]=presence1, [3]=dx2, [4]=dy2, [5]=presence2
            target_map = np.zeros((gh, gw, 6), dtype=np.float32)

            cell_w = self.size[0] / gw
            cell_h = self.size[1] / gh

            for lane in lanes:
                if len(lane) < 2:
                    continue
                # 인접 점끼리 선분 -> 중간점
                for i in range(len(lane)-1):
                    x1, y1 = lane[i]
                    x2, y2 = lane[i+1]

                    gradient, bias = self.calculate_gradient_bias(x1, y1, x2, y2)
                    start_x, start_y = x1, y1
                    
                    # while True:
                    for _ in range(gh):
                        # first start point
                        row, col = self.get_grid_cell(start_x, start_y, cell_w, cell_h, gw, gh)

                        end_x, end_y = self.compute_end_point(start_x, start_y, gradient, bias, row, cell_h, cell_w, col, x2, y2, gw, gh)
                        midx, midy = self.compute_midpoint(start_x, end_x, start_y, end_y)
                    
                        if 0 <= row < gh and 0 <= col < gw:
                            self.push_to_points(target_map, midx, midy, row, col, cell_w, cell_h)
                        
                        if end_y == y2:
                            break
                        start_x = end_x; start_y = end_y;
                    
            target_map = torch.from_numpy(target_map)
            targets_list.append(target_map)
        return targets_list

    def __getitem__(self, idx):
        """
        Returns:
            image_tensor:  shape (C, H, W)
            lanes:         list of lanes, each lane is a list of (x, y)
            img_path:      string path to original image
        """
        img_path = self.image_paths[idx]
        xml_path = self.xml_paths[idx]
        

        # 1) Read and convert image to a float32 tensor in [0,1]
        
        image = cv2.imread(img_path)
        ori_h, ori_w, _ = image.shape
        
        image_np = np.array(image, dtype=np.float32) / 255.0
        #resize
        image_np = cv2.resize(image_np, self.size)
        image_np = image_np[:, :, ::-1].copy() # BGR to RGB
        
        # shape (H, W, 3) -> (3, H, W)
        image_np = image_np.transpose((2, 0, 1))
        image_tensor = torch.from_numpy(image_np)

        # 2) Parse lane coordinates from xml
        if os.path.exists(xml_path):
            lanes = parse_lane_xml(xml_path)
            # print(f"lanes: {len(lanes)}, lanes[0] len : {len(lanes[0])}")
            for lane in lanes:
                for point in lane:
                    point[0] = point[0] * self.size[0] / ori_w
                    point[1] = point[1] * self.size[1] / ori_h
        else:
            lanes = []
        
        if self.transform:
            image_tensor, lanes = self.transform(image_tensor, lanes)
        
        targets_list = self.generate_multi_grid_target(lanes)
        targets_list = [t.view(-1, 6) for t in targets_list]
        targets_list = torch.cat(targets_list, dim=0)
        
        return image_tensor, targets_list #lanes #targets_list


def my_collate_fn(batch):
    """
    Custom collate function to handle variable-size lane data.
    batch: list of (image_tensor, lanes, img_path)
    """
    images = [item[0] for item in batch]
    lanes_list = [item[1] for item in batch]
    

    images = torch.stack(images, dim=0)
    return images, lanes_list


def get_dataloader(data_train_dirs, data_test_dirs, batch_size=64, local_rank=-1, world_size=1, num_workers=6):
    
    train_transform = LaneAugmentation()
    # Dataset
    train_dataset = LaneClusterDataset(data_train_dirs, transform=train_transform)
    test_dataset = LaneClusterDataset(data_test_dirs, transform=None)

    if local_rank != -1:
        from torch.utils.data.distributed import DistributedSampler
        # Sampler for distributed training
        train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=local_rank, shuffle=True)
        val_sampler = DistributedSampler(test_dataset, num_replicas=world_size, rank=local_rank, shuffle=False)

        print(f"Using distributed training with num_workers {num_workers}, batch_size {batch_size}")

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=True,
            prefetch_factor=2,
            persistent_workers=True
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            sampler=val_sampler,
            num_workers=num_workers,
            pin_memory=True,
            prefetch_factor=2,
            persistent_workers=True
        )
    else:
        # Non-distributed mode
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )

    return train_loader, test_loader



def decode_and_draw_dots(img_np, targets, grid_sizes):
    """
    Decode the flat target tensor ([2100, 6]) back to grid-based ([grid_H, grid_W, 6]) and draw dots.
    
    Args:
        img_np: Input image (H, W, 3).
        targets: Flattened tensor, shape [N, 6].
        grid_sizes: List of grid sizes, e.g., [[40, 40], [20, 20], [10, 10]].
        color: Color for the first slot dots.
        thickness: Thickness for drawing.
    """
    start_idx = 0
    colors =[ (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
    for it_step, (grid_h, grid_w) in enumerate(grid_sizes):
        # Calculate the number of elements for this grid
        num_cells = grid_h * grid_w

        # Extract the part of the flattened tensor corresponding to this grid
        grid_targets = targets[start_idx:start_idx + num_cells]
        start_idx += num_cells

        # Reshape to [grid_H, grid_W, 6]
        grid_targets = grid_targets.view(grid_h, grid_w, 6)

        # Draw dots for this grid
        cell_h = img_np.shape[0] / grid_h
        cell_w = img_np.shape[1] / grid_w
        
        

        for i in range(grid_h):
            for j in range(grid_w):
                draw_flag = False
                
                if grid_targets[i, j, 2] > 0.5:  # Slot 1
                    dx = grid_targets[i, j, 0]
                    dy = grid_targets[i, j, 1]
                    draw_flag = True
                if grid_targets[i, j, 5] > 0.5:  # Slot 2
                    dx = grid_targets[i, j, 3]
                    dy = grid_targets[i, j, 4]
                    draw_flag = True
                if draw_flag:
                    x = int(j * cell_w + cell_w / 2 + dx * cell_w / 2)
                    y = int(i * cell_h + cell_h / 2 + dy * cell_h / 2)
                    cv2.circle(img_np, (x, y), 2, colors[it_step], -1)

    return img_np

def draw_lanes_on_image(img_np, lanes, color_list=None, thickness=2):
    """
    Given a (H, W, 3) uint8 image (C-contiguous) and lane coords,
    draw the lane lines in-place using OpenCV.
    """
    if color_list is None:
        color_list = [
            (255, 0, 0),   (0, 255, 0),   (0, 0, 255),
            (255, 255, 0), (255, 0, 255), (0, 255, 255),
            (255, 255, 255)
        ]
    step_size = img_np.shape[0] // 20
    for i in range(0, img_np.shape[0], step_size):
        cv2.line(img_np, (0, i), (img_np.shape[1], i), (255, 255, 255), 1)
        cv2.line(img_np, (i, 0), (i, img_np.shape[0]), (255, 255, 255), 1)
    for lane_idx, lane in enumerate(lanes):
        color = color_list[lane_idx % len(color_list)]
        for i in range(len(lane) - 1):
            x1, y1 = lane[i]
            x2, y2 = lane[i+1]
            cv2.circle(img_np, (int(x1), int(y1)), 2, color, -1)
            cv2.circle(img_np, (int(x2), int(y2)), 2, color, -1)
            # cv2.line(
            #     img_np,
            #     (int(x1), int(y1)),
            #     (int(x2), int(y2)),
            #     color=color,
            #     thickness=thickness
            # )
    return img_np




if __name__ == "__main__":
    # Example usage
    TRAIN_DIRS = ["/home/apetech2/Datasets/Lane_Detection/test_samples",]  # adjust as needed
    TEST_DIRS  = ["/home/apetech2/Datasets/Lane_Detection/test_samples",]  # adjust as needed
    
    DISPLAY_FLAG = 0 # 0: Display off, 1: Display on

    SAVE_DIR = "./sample_datas"
    # 1. Create dataloaders (no transforms)
    train_loader, test_loader = get_dataloader(TRAIN_DIRS, TEST_DIRS, batch_size=2)

    # 2. Create an instance of LaneAugmentation to apply manually
    transform = LaneAugmentation()

    for it, (imgs, lanes_batch) in enumerate(train_loader):
        """
        imgs:   (B, 3, H, W)
        lanes_batch: list of length B, each is a list of lanes
        paths:  list of length B (strings)
        """

        print("Batch", it)
        print("Image tensor shape:", imgs.shape)
        print("Number of lane sets in this batch:", len(lanes_batch))

        # We'll just visualize the first sample in this batch
        sample_img_tensor = imgs[0]         # shape (3, H, W)
        sample_lanes      = lanes_batch[0]
        # print("sample_lanes : ", sample_lanes.shape)
        # mask = sample_lanes[:, :, 2] > 0.5
        # positive_anchor = sample_lanes[mask]
        # print("positive_anchor : ", positive_anchor)

        # Convert to NumPy for original (no augmentation) display
        sample_img_np_orig = sample_img_tensor.permute(1, 2, 0).cpu().numpy()  # (H, W, 3)
        sample_img_np_orig = (sample_img_np_orig * 255).astype('uint8')
        sample_img_np_orig = np.ascontiguousarray(sample_img_np_orig)

        # 3. Apply augmentation manually
        #    We must pass the sample_img_tensor + lanes to the augmentation
        # aug_img_tensor, aug_lanes = transform(sample_img_tensor, sample_lanes)

        # 4. Draw the lanes on each image
        
        ori_draw_img = decode_and_draw_dots(sample_img_np_orig, sample_lanes, grid_sizes=[[60,60],[30,30],[15,15]])  # original lanes
        # ori_draw_img = draw_lanes_on_image(sample_img_np_orig, sample_lanes, thickness=2)  # original lanes
        # draw_lanes_on_image(aug_img_np, aug_lanes)             # augmented lanes
        
        save_path = os.path.join(SAVE_DIR, f"batch_{it}_grid2.jpg")
        cv2.imwrite(save_path, ori_draw_img)

        # # 5. Show side by side
        if DISPLAY_FLAG == 1:
            plt.figure(figsize=(12, 12))

            plt.subplot(1, 2, 1)
            plt.title("Original")
            plt.imshow(sample_img_np_orig)
            plt.axis("off")

            plt.subplot(1, 2, 2)
            plt.title("Augmented")
            plt.imshow(aug_img_np)
            plt.axis("off")

            # plt.suptitle(f"Batch {it}, Path: {sample_path}")
            # plt.show()

            if it > 5:
                break