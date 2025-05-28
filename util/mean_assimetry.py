import numpy as np
import cv2
from math import ceil, floor
from skimage.filters import threshold_otsu

def rotate(mask, degrees):
    h, w = mask.shape
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, degrees, 1.0)
    rotated = cv2.warpAffine(mask.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST)
    return rotated > 0

def asymmetry(mask):
    row_mid, col_mid = mask.shape[0] / 2, mask.shape[1] / 2

    upper_half = mask[:ceil(row_mid), :]
    lower_half = mask[floor(row_mid):, :]
    left_half = mask[:, :ceil(col_mid)]
    right_half = mask[:, floor(col_mid):]

    flipped_lower = np.flip(lower_half, axis=0)
    flipped_right = np.flip(right_half, axis=1)

    hori_xor_area = np.logical_xor(upper_half, flipped_lower)
    vert_xor_area = np.logical_xor(left_half, flipped_right)

    total_pxls = np.sum(mask)
    if total_pxls == 0:
        return 0.0

    hori_asymmetry_pxls = np.sum(hori_xor_area)
    vert_asymmetry_pxls = np.sum(vert_xor_area)

    asymmetry_score = (hori_asymmetry_pxls + vert_asymmetry_pxls) / (total_pxls * 2)
    return round(asymmetry_score, 4)

def rotation_asymmetry(mask, n: int):
    scores = {}
    for i in range(n):
        degrees = 90 * i / n
        rotated = rotate(mask, degrees)
        scores[degrees] = asymmetry(rotated)
    return scores

def mean_asymmetry(image, rotations=30):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    try:
        threshold = threshold_otsu(gray)
        mask = gray > threshold
    except ValueError:
        mask = gray > 30  # fallback if Otsu fails

    if np.sum(mask) == 0:
        return 0.0

    scores = rotation_asymmetry(mask, rotations)
    mean_score = sum(scores.values()) / len(scores)

    return round(mean_score, 4)


