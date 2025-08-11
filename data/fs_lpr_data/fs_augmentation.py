## fs_augmentation.py
# TODO
import math
import torch
import torch.nn.functional as F
import torch.nn as nn
import torch.fft as fft

class LPRAugmentation(object):
    def __init__(self, size=224):
        
        self.augment = Compose([
            # not used
            # AddGaussianNoise(mean=0., std=0.1),
            
            # 
            RandomRotate(angle_range=(-30, 30), prob=0.5),
            GaussianFilter(kernel_size=5, sigma=1.0, prob=0.5),
            CropAndShift(vertical_percent=0.05, horizontal_percent=0.05, prob=0.5),
            ZoomOut(zoom_range=(0.9, 0.95), prob=0.5),                                      # add 0305
            MotionBlur(kernel_size=5, angle_range=(-45,45), prob=0.5),    
            PerspectiveTransform(scale=(0.1, 0.4), prob=0.5),
            JPEGCompression(quality_range=(70,90), prob=0.5),             
            RandomFog(fog_intensity_range=(0.2, 0.5), prob=0.2),
            OpticalDistortion(distort_limit=0.08, shift_limit=0.08, prob=0.5),
            RandomBrightness(brightness_range=(-0.2, 0.2), prob=0.5),                       # add 0305
            RandomContrast(contrast_range=(0.8, 1.2), prob=0.5),                            # add 0305
        ])

    def __call__(self, img):
        return self.augment(img)
    
class Compose(object):
    """Composes several augmentations together.
    Args:
        transforms (List[Transform]): list of transforms to compose.
    Example:
        >>> augmentations.Compose([
        >>>     transforms.CenterCrop(10),
        >>>     transforms.ToTensor(),
        >>> ])
    """

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img):
        for t in self.transforms:
            img  = t.forward(img)
        return img

class RandomRotate(nn.Module):
    def __init__(self, angle_range=(-30, 30), prob=0.5):
        super(RandomRotate, self).__init__()
        self.angle_range = angle_range
        self.prob = prob

    def forward(self, input_image):
        
        if torch.rand(1).item() > self.prob:
            return input_image
        
        angle = torch.empty(1).uniform_(*self.angle_range).item()
        
        # 회전 행렬 생성
        theta = math.radians(angle)
        rotation_matrix = torch.tensor([
            [math.cos(theta), -math.sin(theta), 0],
            [math.sin(theta), math.cos(theta), 0]
        ], dtype=torch.float32)

        # 입력 이미지 회전
        grid = F.affine_grid(rotation_matrix.unsqueeze(0), input_image.unsqueeze(0).size(), align_corners=False)
        rotated_input = F.grid_sample(input_image.unsqueeze(0), grid, align_corners=False, mode='bilinear').squeeze(0)

        return rotated_input

class GaussianFilter(nn.Module):
    def __init__(self, kernel_size=5, sigma=1.0, prob=0.5):
        super(GaussianFilter, self).__init__()
        self.kernel_size = kernel_size
        self.sigma = sigma
        self.prob = prob

    def forward(self, input_image):
        if torch.rand(1).item() < self.prob:
            return input_image
        x_coord = torch.arange(self.kernel_size)
        x_grid = x_coord.repeat(self.kernel_size).view(self.kernel_size, self.kernel_size)
        y_grid = x_grid.t()
        xy_grid = torch.stack([x_grid, y_grid], dim=-1).float()

        mean = (self.kernel_size - 1) / 2.
        variance = self.sigma ** 2.

        gaussian_kernel = (1. / (2. * math.pi * variance)) * \
                          torch.exp(-torch.sum((xy_grid - mean) ** 2., dim=-1) / (2 * variance))

        gaussian_kernel = gaussian_kernel / torch.sum(gaussian_kernel)

        # 3채널에 대한 커널 생성
        # gaussian_kernel = gaussian_kernel.view(1, 1, self.kernel_size, self.kernel_size)
        # gaussian_kernel = gaussian_kernel.repeat(3, 1, 1, 1)

        # 가우시안 필터 적용
        # padding = (self.kernel_size - 1) // 2
        # filtered_image = F.conv2d(input_image.unsqueeze(0), gaussian_kernel, padding=padding, groups=3).squeeze(0)
        # 1채널에 대한 가우시안 커널 생성
        gaussian_kernel = gaussian_kernel.view(1, 1, self.kernel_size, self.kernel_size)  # 1채널용 필터

        # 가우시안 필터 적용
        padding = (self.kernel_size - 1) // 2
        filtered_image = F.conv2d(input_image.unsqueeze(0), gaussian_kernel, padding=padding, groups=1).squeeze(0)

        return filtered_image

class AddGaussianNoise(nn.Module):
    def __init__(self, mean=0., std=1., prob=0.5):
        super(AddGaussianNoise, self).__init__()
        self.mean = mean
        self.std = std
        self.prob = prob

    def forward(self, input_image):
        
        if torch.rand(1).item() < self.prob:
            return input_image
        noise = torch.randn_like(input_image) * self.std + self.mean
        
        # 노이즈를 이미지에 추가
        noisy_image = input_image + noise
        
        # 이미지 값을 0-1 범위로 클리핑
        noisy_image = torch.clamp(noisy_image, 0., 1.)
        
        return noisy_image
    
class CropAndShift(nn.Module):
    def __init__(self, vertical_percent=0.05, horizontal_percent=0.05, prob=0.5):
        super(CropAndShift, self).__init__()
        self.vertical_percent = vertical_percent
        self.horizontal_percent = horizontal_percent
        self.prob = prob

    def forward(self, input_image):
        if torch.rand(1).item() < self.prob:
            return input_image
        _, h, w = input_image.shape
        
        # Calculate crop sizes
        vertical_crop = int(h * self.vertical_percent)
        horizontal_crop = int(w * self.horizontal_percent)
        
        # Random crop amounts
        top_crop = torch.randint(0, vertical_crop + 1, (1,)).item()
        bottom_crop = vertical_crop - top_crop
        left_crop = torch.randint(0, horizontal_crop + 1, (1,)).item()
        right_crop = horizontal_crop - left_crop
        
        # Crop the image
        cropped = input_image[:, top_crop:h-bottom_crop, left_crop:w-right_crop]
        
        # Pad to original size (this effectively shifts the image)
        # padded = F.pad(cropped, (left_crop, right_crop, top_crop, bottom_crop), mode='constant', value=0)
        
        # return padded
        
        
        resize = F.interpolate(cropped.unsqueeze(0), size=(h, w), mode='bilinear', align_corners=False)
        
        return resize.squeeze(0)
    
class ZoomOut(nn.Module):
    def __init__(self, zoom_range=(0.8, 0.95), prob=0.5):
        super(ZoomOut, self).__init__()
        self.zoom_range = zoom_range
        self.prob = prob

    def forward(self, input_image):
        if torch.rand(1).item() > self.prob:
            return input_image
        
        C, H, W = input_image.shape
        
        zoom_factor = torch.empty(1).uniform_(*self.zoom_range).item()
        
        new_H = int(H * zoom_factor)
        new_W = int(W * zoom_factor)
        
        zoomed_out = F.interpolate(input_image.unsqueeze(0), size=(new_H, new_W), mode='bilinear', align_corners=False)
        
        pad_H = H - new_H
        pad_W = W - new_W
        
        pad_top = pad_H // 2
        pad_bottom = pad_H - pad_top
        pad_left = pad_W // 2
        pad_right = pad_W - pad_left
        
        padded = F.pad(zoomed_out, (pad_left, pad_right, pad_top, pad_bottom), mode='constant', value=128)
        
        return padded.squeeze(0)



class MotionBlur(nn.Module):
    def __init__(self, kernel_size=5, angle_range=(-45, 45), prob=0.5):
        super(MotionBlur, self).__init__()
        self.kernel_size = kernel_size
        self.angle_range = angle_range
        self.prob = prob

    def forward(self, input_image):
        if torch.rand(1).item() > self.prob:
            return input_image
        angle = math.radians(torch.empty(1).uniform_(*self.angle_range).item())

        # Create a linear horizontal kernel
        kernel = torch.zeros((self.kernel_size, self.kernel_size))
        kernel[self.kernel_size // 2, :] = 1.0
        kernel = self.rotate_kernel(kernel, angle)
        kernel = kernel / kernel.sum()

        kernel = kernel.view(1, 1, self.kernel_size, self.kernel_size)
        C, H, W = input_image.shape
        blurred = F.conv2d(input_image.unsqueeze(0), kernel, padding=self.kernel_size // 2, groups=1).squeeze(0)
        return blurred

    def rotate_kernel(self, kernel, angle):
        kH, kW = kernel.shape
        theta = torch.tensor([
            [math.cos(angle), -math.sin(angle), 0],
            [math.sin(angle),  math.cos(angle), 0]
        ], dtype=torch.float32).unsqueeze(0)

        kernel = kernel.unsqueeze(0).unsqueeze(0) # (1,1,H,W)
        grid = F.affine_grid(theta, size=kernel.size(), align_corners=False)
        rotated_kernel = F.grid_sample(kernel, grid, align_corners=False)
        return rotated_kernel.squeeze(0).squeeze(0)


class PerspectiveTransform(nn.Module):
    def __init__(self, scale=(0.1, 0.4), prob=0.5):
        super(PerspectiveTransform, self).__init__()
        
        
        self.scale = scale
        self.prob = prob

    def forward(self, input_image):
        import random
        import cv2
        import numpy as np
        """
        Applies a random perspective transformation to the input image.

        Parameters:
        - input_image (torch.Tensor): Image tensor in C x H x W format.

        Returns:
        - warped_image (torch.Tensor): Transformed image tensor.
        """
        if random.random() > self.prob:
            return input_image

        # Convert tensor to NumPy array and transpose to H x W x C
        image_np = input_image.permute(1, 2, 0).cpu().numpy()
        
        # Handle image normalization
        if image_np.max() <= 1.0:
            image_np = (image_np * 255).astype(np.uint8)
        else:
            image_np = image_np.astype(np.uint8)

        # Ensure the image has three dimensions
        if image_np.ndim == 2:
            # Grayscale image without channel dimension
            image_np = np.expand_dims(image_np, axis=2)
        elif image_np.shape[2] == 1:
            # Grayscale image with channel dimension
            pass  # No action needed
        elif image_np.shape[2] == 3:
            # RGB image
            pass  # No action needed
        else:
            raise ValueError(f"Unsupported number of channels: {image_np.shape[2]}")

        H, W = image_np.shape[:2]

        # Define source points
        src_pts = np.float32([
            [0, 0],
            [W, 0],
            [0, H],
            [W, H]
        ])

        # Generate random shifts within the scale range
        max_shift_x = self.scale[0] * W
        max_shift_y = self.scale[1] * H

        shifts = np.random.uniform(-1, 1, (4, 2)).astype(np.float32)
        shifts[:, 0] *= max_shift_x
        shifts[:, 1] *= max_shift_y

        dst_pts = src_pts + shifts

        # Find minimal coordinates to calculate offsets
        min_x = np.min(dst_pts[:, 0])
        min_y = np.min(dst_pts[:, 1])

        # Calculate offsets to shift dst_pts into positive coordinates
        offset_x = -min_x if min_x < 0 else 0
        offset_y = -min_y if min_y < 0 else 0

        # Adjust dst_pts by offsets
        dst_pts[:, 0] += offset_x
        dst_pts[:, 1] += offset_y

        # Determine new canvas size
        max_x = np.max(dst_pts[:, 0])
        max_y = np.max(dst_pts[:, 1])

        new_W = int(math.ceil(max_x))
        new_H = int(math.ceil(max_y))

        if 0:
            # **Debugging Statements**
            print("---- PerspectiveTransform Debugging ----")
            print(f"Original Image Shape: (H, W, C) = ({H}, {W}, {image_np.shape[2]})")
            print(f"src_pts:\n{src_pts}")
            print(f"dst_pts:\n{dst_pts}")
            print(f"src_pts.shape: {src_pts.shape}, dtype: {src_pts.dtype}")
            print(f"dst_pts.shape: {dst_pts.shape}, dtype: {dst_pts.dtype}")
            print(f"new_W: {new_W}, new_H: {new_H}")
            print("----------------------------------------")

        # Validation Checks
        assert src_pts.shape == (4, 2), f"src_pts shape is {src_pts.shape}, expected (4, 2)"
        assert dst_pts.shape == (4, 2), f"dst_pts shape is {dst_pts.shape}, expected (4, 2)"
        assert src_pts.dtype == np.float32, f"src_pts dtype is {src_pts.dtype}, expected float32"
        assert dst_pts.dtype == np.float32, f"dst_pts dtype is {dst_pts.dtype}, expected float32"
        assert np.isfinite(dst_pts).all(), "dst_pts contains non-finite values"

        # Compute the homography matrix
        homography_matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)

        # Apply the perspective warp
        warped_image = cv2.warpPerspective(
            image_np,
            homography_matrix,
            (new_W, new_H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)  # Black padding
        )

        # **Post-Transformation Debugging**
        warped_image = cv2.resize(warped_image, (W, H))
        # print(f"warped_image.shape: {warped_image.shape}")

        # Handle grayscale images after warpPerspective
        if warped_image.ndim == 2:
            # Grayscale image without channel dimension
            warped_image = np.expand_dims(warped_image, axis=2)
        elif warped_image.shape[2] == 1:
            # Grayscale image with channel dimension
            pass  # No action needed
        elif warped_image.shape[2] == 3:
            # RGB image
            pass  # No action needed
        else:
            raise ValueError(f"Unsupported number of channels after warp: {warped_image.shape[2]}")

        # Convert back to torch.Tensor and normalize to [0,1] if needed
        warped_image = torch.from_numpy(warped_image).permute(2, 0, 1).float()

        if warped_image.max() > 1.0:
            warped_image /= 255.0

        return warped_image
    
class JPEGCompression(nn.Module):
    def __init__(self, quality_range=(70,90), prob=0.5):
        super(JPEGCompression, self).__init__()
        self.quality_range = quality_range
        self.prob = prob

    def forward(self, input_image):
        if torch.rand(1).item() > self.prob:
            return input_image
        C, H, W = input_image.shape
        img_np = (input_image.cpu().numpy() * 255.0).clip(0,255).astype('uint8')

        from PIL import Image
        from io import BytesIO
        import numpy as np

        # Assuming grayscale (C=1)
        pil_img = Image.fromarray(img_np[0], mode='L')

        quality = int(torch.randint(self.quality_range[0], self.quality_range[1]+1, (1,)).item())
        buffer = BytesIO()
        pil_img.save(buffer, format='JPEG', quality=quality)
        buffer.seek(0)
        compressed_img = Image.open(buffer).convert('L')

        compressed_np = np.array(compressed_img).astype(np.float32)/255.0
        compressed_np = compressed_np[np.newaxis, ...] # (1,H,W)
        compressed_tensor = torch.from_numpy(compressed_np)
        return compressed_tensor


class RandomFog(nn.Module):
    def __init__(self, fog_intensity_range=(0.3, 0.8), prob=0.5):
        """
        Args:
            fog_intensity_range: Tuple specifying the range of fog intensity.
            prob: Probability of applying the fog effect.
        """
        super(RandomFog, self).__init__()
        self.fog_intensity_range = fog_intensity_range
        self.prob = prob

    def forward(self, input_image):
        if torch.rand(1).item() > self.prob:
            return input_image
        _, H, W = input_image.shape

        # Generate fog overlay
        fog_intensity = torch.empty(1).uniform_(*self.fog_intensity_range).item()
        fog = torch.ones_like(input_image) * fog_intensity  # Uniform white fog

        # Blend the fog overlay with the input image
        fogged_image = input_image * (1 - fog_intensity) + fog * fog_intensity
        fogged_image = torch.clamp(fogged_image, 0., 1.)
        return fogged_image



class OpticalDistortion(nn.Module):
    def __init__(self, distort_limit=0.05, shift_limit=0.05, prob=0.5):
        """
        Args:
            distort_limit: Maximum amount of distortion.
            shift_limit: Maximum amount of shift in pixels.
            prob: Probability of applying the distortion.
        """
        super(OpticalDistortion, self).__init__()
        self.distort_limit = distort_limit
        self.shift_limit = shift_limit
        self.prob = prob

    def forward(self, input_image):
        if torch.rand(1).item() > self.prob:
            return input_image
        _, H, W = input_image.shape

        # Generate a mesh grid
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing='ij')
        xx = xx.clone()
        yy = yy.clone()

        # Apply random distortion
        distort = torch.empty(1).uniform_(-self.distort_limit, self.distort_limit).item()
        shift_x = torch.empty(1).uniform_(-self.shift_limit, self.shift_limit).item()
        shift_y = torch.empty(1).uniform_(-self.shift_limit, self.shift_limit).item()

        r = torch.sqrt(xx**2 + yy**2)
        distortion = 1 + distort * r**2

        warped_x = xx * distortion + shift_x
        warped_y = yy * distortion + shift_y

        # Create sampling grid
        grid = torch.stack((warped_x, warped_y), dim=-1).unsqueeze(0)  # (1, H, W, 2)
        warped_image = F.grid_sample(input_image.unsqueeze(0), grid, mode='bilinear', align_corners=False).squeeze(0)
        return warped_image

class RandomBrightness(nn.Module):
    def __init__(self, brightness_range=(-0.2, 0.2), prob=0.5):
        super(RandomBrightness, self).__init__()
        self.brightness_range = brightness_range
        self.prob = prob

    def forward(self, input_image):
        if torch.rand(1).item() > self.prob:
            return input_image
        
        brightness_factor = torch.empty(1).uniform_(*self.brightness_range).item()
        brightened_image = input_image + brightness_factor
        return torch.clamp(brightened_image, 0.0, 1.0)

class RandomContrast(nn.Module):
    def __init__(self, contrast_range=(0.8, 1.2), prob=0.5):
        super(RandomContrast, self).__init__()
        self.contrast_range = contrast_range
        self.prob = prob

    def forward(self, input_image):
        if torch.rand(1).item() > self.prob:
            return input_image
        
        contrast_factor = torch.empty(1).uniform_(*self.contrast_range).item()
        mean = torch.mean(input_image, dim=[1, 2], keepdim=True)
        contrasted_image = (input_image - mean) * contrast_factor + mean
        return torch.clamp(contrasted_image, 0.0, 1.0)