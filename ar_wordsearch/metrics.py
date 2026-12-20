import os
import time
import cv2
import matplotlib.pyplot as plt
import numpy as np
def compute_psnr(ref_img: np.ndarray, test_img: np.ndarray, max_val: float = 255.0) -> float:
    if ref_img.shape != test_img.shape:
        raise ValueError(f"Shape mismatch: ref={ref_img.shape}, test={test_img.shape}")
    ref_f = ref_img.astype(np.float64)
    test_f = test_img.astype(np.float64)
    mse = np.mean((ref_f - test_f) ** 2)
    if mse == 0.0:
        return float("inf")

    return float(10.0 * np.log10((max_val ** 2) / mse))
def evaluate_single_filter(filter_fn, ref_img, degraded_img, filter_name, repeats: int = 30):
    filtered_image = filter_fn(degraded_img)
    psnr_value = compute_psnr(ref_img, filtered_image)
    times_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = filter_fn(degraded_img)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    avg_time_ms = float(np.mean(times_ms))
    return filtered_image, psnr_value, avg_time_ms
