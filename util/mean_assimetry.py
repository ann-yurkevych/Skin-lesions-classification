import numpy as np
import cv2
from math import ceil, floor
from skimage.filters import threshold_otsu

#rotating the mask around its center by a given angle

def rotate(mask, degrees):
    h, w = mask.shape       
    center = (w // 2, h // 2)   #finding the rotation center/image center
    M = cv2.getRotationMatrix2D(center, degrees, 1.0)   #transformation matrix for 2D rotation
    rotated = cv2.warpAffine(mask.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST) #applying rotation
    return rotated > 0 

#finding the middle row/column along which it splits the mask into two to compare the two sides whether they're symmetric or not

def asymmetry(mask):
    row_mid, col_mid = mask.shape[0] / 2, mask.shape[1] / 2

    upper_half = mask[:ceil(row_mid), :]
    lower_half = mask[floor(row_mid):, :]   #splitting the mask to upper/lower halves and left and right halves
    left_half = mask[:, :ceil(col_mid)]
    right_half = mask[:, floor(col_mid):]

    flipped_lower = np.flip(lower_half, axis=0)     #flipping lower and right half; lower turns upside down, right gets mirrored to the left
    flipped_right = np.flip(right_half, axis=1)     

    hori_xor_area = np.logical_xor(upper_half, flipped_lower)   #checking for differences between mirrored halves
    vert_xor_area = np.logical_xor(left_half, flipped_right)

    total_pxls = np.sum(mask)   #total number of lesion pixels
    if total_pxls == 0:         #if the mask is empty we return 0, since there's no point checking for assymetry
        return 0.0

    hori_asymmetry_pxls = np.sum(hori_xor_area)  #counts assymetric pixels from both axes
    vert_asymmetry_pxls = np.sum(vert_xor_area)

    asymmetry_score = (hori_asymmetry_pxls + vert_asymmetry_pxls) / (total_pxls * 2)    #normalizing assymetry by total lesion size
    return round(asymmetry_score, 4)    #returns a score between 0(symmetric) and 1(assymetric) about how assymetryc the lesion is

#get assymetry scores at multiple small rotations

def rotation_asymmetry(mask, n: int):   
    scores = {}
    for i in range(n):          #performs n rotations of the mask
        degrees = 90 * i / n
        rotated = rotate(mask, degrees)
        scores[degrees] = asymmetry(rotated)    #getting the assymetry score across all rotations for the same picture
    return scores

#calculate mean assymetry

def mean_asymmetry(image, rotations=30):
    # Ensure the input is BGR (OpenCV-style)
    if image.shape[2] == 3:  # RGB → BGR
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  #convert RGB image into grayscale 

    try:
        threshold = threshold_otsu(gray)    #binarizing the grayscale image using Otsu's method
        mask = gray > threshold             
    except ValueError:
        mask = gray > 30  # fallback if Otsu fails, we go back to fixed threshold

    if np.sum(mask) == 0:      #return 0 is the mask is empty
        return 0.0

    scores = rotation_asymmetry(mask, rotations)    #getting assymetry scores across multiple rotations
    mean_score = sum(scores.values()) / len(scores) #calculates the mean of the scores

    return round(mean_score, 4) #returns rounded mean to 4 decimals


