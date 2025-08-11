import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

class Compose(object):
    """
    Composes several augmentations together.
    """
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img, lanes):
        for t in self.transforms:
            img, lanes = t(img, lanes)
        return img, lanes


import math
import random
import cv2
import torch
import numpy as np
import torch.nn as nn


def tensor_to_numpy(img_tensor):
    # Convert PyTorch tensor to NumPy array
    img_numpy = img_tensor.permute(1, 2, 0).cpu().numpy()  # Convert (C, H, W) to (H, W, C)
    img_numpy = (img_numpy * 255).astype(np.uint8)  # Scale to [0, 255] for OpenCV
    return img_numpy


def numpy_to_tensor(img_numpy):
    # Convert NumPy array to PyTorch tensor
    img_tensor = torch.from_numpy(img_numpy.astype(np.float32) / 255.0)  # Scale to [0, 1]
    img_tensor = img_tensor.permute(2, 0, 1)  # Convert (H, W, C) to (C, H, W)
    return img_tensor


class RandomRotate(nn.Module):
    """
    Randomly rotate the image (and the lane coordinates) by a selected angle using OpenCV.
    """
    def __init__(self, angle_range=(-5, 5), prob=1.0):
        super(RandomRotate, self).__init__()
        self.angle_range = angle_range
        self.prob = prob

    def forward(self, img, lanes):
        if random.random() > self.prob:
            return img, lanes

        # Convert the PyTorch tensor to a NumPy array for OpenCV
        img_numpy = tensor_to_numpy(img)

        # Randomly select an angle for rotation
        angle_deg = random.uniform(*self.angle_range)
        print(f"Selected Rotation Angle (degrees): {angle_deg}")

        # Get the image center and rotation matrix
        H, W, _ = img_numpy.shape
        center = (W / 2, H / 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle_deg, scale=1.0)

        # Rotate the image using OpenCV
        rotated_img_numpy = cv2.warpAffine(
            img_numpy,
            rotation_matrix,
            (W, H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )

        # Transform the lane coordinates
        new_lanes = []
        for lane in lanes:
            new_lane = []
            for (x, y) in lane:
                # Apply the rotation matrix to each coordinate
                point = np.array([x, y, 1])
                rotated_point = np.dot(rotation_matrix, point)
                new_lane.append((rotated_point[0], rotated_point[1]))
            new_lanes.append(new_lane)

        # Convert the rotated image back to a PyTorch tensor
        rotated_img_tensor = numpy_to_tensor(rotated_img_numpy)

        # Visualization (Optional)
        # cv2.imshow("Original Image", img_numpy)
        # cv2.imshow("Rotated Image", rotated_img_numpy)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()

        return rotated_img_tensor, new_lanes




class RandomHorizontalFlip(nn.Module):
    """
    Randomly flip the image (and lane coordinates) horizontally.
    """
    def __init__(self, prob=1.0):
        super(RandomHorizontalFlip, self).__init__()
        self.prob = prob

    def forward(self, img, lanes):
        if random.random() > self.prob:
            return img, lanes

        _, H, W = img.shape
        flipped_img = torch.flip(img, dims=[2])

        new_lanes = []
        for lane in lanes:
            new_lane = []
            for (x, y) in lane:
                x_new = W - 1 - x
                y_new = y
                new_lane.append((x_new, y_new))
            new_lanes.append(new_lane)

        return flipped_img, new_lanes


class LaneAugmentation(object):
    """
    Container to hold your sequence of augmentations.
    """
    def __init__(self):
        self.augment = Compose([
            RandomRotate(angle_range=(-10, 10), prob=1.0),
            RandomHorizontalFlip(prob=1.0),
        ])

    def __call__(self, img, lanes):
        return self.augment(img, lanes)
