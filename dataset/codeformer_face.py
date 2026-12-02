import random

import cv2
import numpy as np
import torch

from dataset.degradation import (
    random_add_gaussian_noise,
    random_add_jpg_compression,
    random_mixed_kernels,
)


class CodeFormerDegradation:
    """Apply blur, downsampling, noise, and JPEG degradation to RGB images."""

    def __init__(
        self,
        blur_kernel_size=41,
        kernel_list=("iso", "aniso", "generalized_iso", "generalized_aniso"),
        kernel_prob=(0.5, 0.5, 0.25, 0.25),
        blur_sigma=(0.1, 15),
        downsample_range=(0.8, 32),
        noise_range=(0, 20),
        jpeg_range=(30, 100),
    ):
        self.blur_kernel_size = blur_kernel_size
        self.kernel_list = kernel_list
        self.kernel_prob = kernel_prob
        self.blur_sigma = blur_sigma
        self.downsample_range = downsample_range
        self.noise_range = noise_range
        self.jpeg_range = jpeg_range

    @torch.no_grad()
    def __call__(self, imgs_hr, scale=None):
        """Degrade a batch of RGB tensors in the range [-1, 1]."""
        device = imgs_hr.device
        batch_size, _, height, width = imgs_hr.shape

        # OpenCV degradation is applied to BGR arrays in the range [0, 1].
        imgs_np = (imgs_hr.cpu().numpy().transpose(0, 2, 3, 1) + 1) / 2
        imgs_np = imgs_np[..., ::-1].astype(np.float32)

        imgs_lq = []
        for index in range(batch_size):
            img = imgs_np[index]
            kernel = random_mixed_kernels(
                self.kernel_list,
                self.kernel_prob,
                self.blur_kernel_size,
                self.blur_sigma,
                self.blur_sigma,
                [-np.pi, np.pi],
                noise_range=None,
            )
            img = cv2.filter2D(img, -1, kernel)

            if scale is None:
                scale = random.uniform(*self.downsample_range)
            scale = float(scale)
            height_lr = int(height // scale)
            width_lr = int(width // scale)
            img = cv2.resize(
                img,
                (width_lr, height_lr),
                interpolation=cv2.INTER_LINEAR,
            )
            img = random_add_gaussian_noise(img, self.noise_range)
            img = random_add_jpg_compression(img, self.jpeg_range)
            img = cv2.resize(
                img,
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            )
            imgs_lq.append(img)

        imgs_lq = np.stack(imgs_lq, axis=0)
        imgs_lq = imgs_lq[..., ::-1].transpose(0, 3, 1, 2)
        imgs_lq = torch.from_numpy(imgs_lq.copy()).to(device)
        return torch.clamp(imgs_lq * 2 - 1, -1, 1)
