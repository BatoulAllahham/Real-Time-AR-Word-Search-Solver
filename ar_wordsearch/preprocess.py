import os
import time
import cv2
import matplotlib.pyplot as plt
import numpy as np
#adding the noise 
def add_gaussian_noise(image: np.ndarray, mean: float = 0, std: float = 15, seed: int | None = 42) -> np.ndarray:
    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
    noise = rng.normal(loc=mean, scale=std, size=image.shape)
    noisy = image.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)
#adding blur to the image
def create_motion_blur_kernel(size: int = 15, angle: float = 45.0) -> np.ndarray:
    kernel = np.zeros((size, size), dtype=np.float32)
    center = size // 2    
    angle_rad = np.deg2rad(angle)
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)    
    for i in range(size):
        offset = i - center
        x = int(round(center + offset * cos_a))
        y = int(round(center + offset * sin_a))
        if 0 <= x < size and 0 <= y < size:
            kernel[y, x] = 1.0    
    kernel_sum = kernel.sum()
    if kernel_sum > 0:
        kernel /= kernel_sum
    
    return kernel
#adding shadow to the image
def add_artificial_shadow(image: np.ndarray, shadow_intensity: float = 0.4) -> np.ndarray:
    h, w = image.shape[:2]
    gradient = np.linspace(0, 1, w).reshape(1, w)
    gradient = np.tile(gradient, (h, 1))
    gradient = np.expand_dims(gradient, axis=-1)
    shadow_mask = np.ones_like(image, dtype=np.float32) - (gradient * shadow_intensity)
    shadowed_img = (image.astype(np.float32) * shadow_mask).astype(np.uint8)
    return shadowed_img
#filters 
def bilateral_filter(img: np.ndarray,d: int = 7,sigma_color: float = 75.0,sigma_space: float = 75.0,) -> np.ndarray:
    if d <= 1:
        return img.copy()
    return cv2.bilateralFilter(img, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    
def gaussian_blur(img: np.ndarray, size: int) -> np.ndarray:
    return cv2.GaussianBlur(img, (size, size), sigmaX=0)
    
def median_blur(img: np.ndarray, size: int) -> np.ndarray:
    if size == 1:
        return img.copy()
    return cv2.medianBlur(img, size)
#adding otsu and adaptive theshold 
def apply_otsu_threshold(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary

def apply_adaptive_threshold(image: np.ndarray, block_size: int = 25, c: int = 10) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(gray, 255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_size,c)
    return binary
    
def resize_to_width(frame: np.ndarray, target_width: int = 640) -> tuple[np.ndarray, float]:
    h, w = frame.shape[:2]
    if w <= target_width or target_width <= 0:
        return frame.copy(), 1.0

    scale = target_width / float(w)
    new_w = int(target_width)
    new_h = max(1, int(round(h * scale)))
    small_frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return small_frame, scale
