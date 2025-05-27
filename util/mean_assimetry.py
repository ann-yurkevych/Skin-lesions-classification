import numpy as np
import cv2
from scipy.ndimage import center_of_mass
from PIL import Image                                          
import os
from math import ceil, floor

'''function crops out empty (zero-valued) space around a binary mask, 
   isolating the smallest rectangle containing the object  '''

def cut_mask(mask):
    '''checks each column and row to see if any pixel is non-zero->returning a boolean array(2x2) the width and height of the image'''
    #this tells us which rows and columns contain the lesion
    cols = np.any(mask, axis=0)
    rows = np.any(mask, axis=1)
    #if no row or column has a non-zero value, the mask is empty
    if not cols.any() or not rows.any():
        return mask
    #we extract the bounds of the lesions by checking the min and max rows&cols in which the lesion can be found
    col_min, col_max = np.where(cols)[0][[0, -1]]
    row_min, row_max = np.where(rows)[0][[0, -1]]
    #returns the cropped mask defined by the bounds+1 to solve the slicing problem
    return mask[row_min:row_max+1, col_min:col_max+1]



def rotate(mask, degrees):
    h, w = mask.shape
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, degrees, 1.0)
    rotated = cv2.warpAffine(mask.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST)
    return rotated > 0

'''
    rotation_asymmetry function computes rotational asymmetry by rotating the lesion mask and checking its symmetry at different angles.

    n: number of angles (e.g. n=4 gives angles 0°, 22.5°, 45°, 67.5°).

    rotate(mask, degrees): rotates the mask by a given angle

    cut_mask(...): crops the mask to the tightest bounding box of the lesion to avoid unnecessary empty space

    asymmetry(...): calculates horizontal and vertical asymmetry
'''

def rotation_asymmetry(mask, n: int):

    asymmetry_scores = {}

    for i in range(n):

        degrees = 90 * i / n

        rotated_mask = rotate(mask, degrees)
        cutted_mask = cut_mask(rotated_mask)

        asymmetry_scores[degrees] = asymmetry(cutted_mask)

    return asymmetry_scores

############

def asymmetry(mask):

    row_mid, col_mid = find_midpoint_v1(mask)

    upper_half = mask[:ceil(row_mid), :]
    lower_half = mask[floor(row_mid):, :]
    left_half = mask[:, :ceil(col_mid)]
    right_half = mask[:, floor(col_mid):]

    flipped_lower = np.flip(lower_half, axis=0)
    flipped_right = np.flip(right_half, axis=1)

    hori_xor_area = np.logical_xor(upper_half, flipped_lower)
    vert_xor_area = np.logical_xor(left_half, flipped_right)

    total_pxls = np.sum(mask)
    hori_asymmetry_pxls = np.sum(hori_xor_area)
    vert_asymmetry_pxls = np.sum(vert_xor_area)

    asymmetry_score = (hori_asymmetry_pxls + vert_asymmetry_pxls) / (total_pxls * 2)

    return round(asymmetry_score, 4)

#################

def find_midpoint_v1(image):
    
    row_mid = image.shape[0] / 2
    col_mid = image.shape[1] / 2
    return row_mid, col_mid

# ###################

# def find_midpoint_v4(mask):
#         summed = np.sum(mask, axis=0)
#         half_sum = np.sum(summed) / 2
#         for i, n in enumerate(np.add.accumulate(summed)):
#             if n > half_sum:
#                 return i

# ###########################

''' Measures how symmetric the shape is, by rotating it multiple times and averaging asymmetry scores:
    Calls another function (defined elsewhere) that rotates the mask n times.
    At each rotation, it compares the shape to its flipped versions and calculates an asymmetry score.
    Returns a dictionary like:
        {0°: 0.12, 3°: 0.13, ..., 87°: 0.10}
'''

def mean_asymmetry(image, rotations = 30):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = gray > 0
    asymmetry_scores = rotation_asymmetry(mask, rotations)
    mean_score = sum(asymmetry_scores.values()) / len(asymmetry_scores)

    return mean_score  
