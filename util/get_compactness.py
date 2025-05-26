import numpy as np
from skimage import color, morphology
def get_compactness(image):

    mask = color.rgb2gray(image)
    area = np.sum(image)

    struct_el = morphology.disk(3)
    mask_eroded = morphology.binary_erosion(mask, struct_el)
    perimeter = np.sum(mask - mask_eroded)

    return perimeter**2 / (4 * np.pi * area)