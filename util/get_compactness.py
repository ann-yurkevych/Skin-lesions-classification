# import numpy as np
# from skimage import color, morphology
# from skimage.filters import threshold_otsu

# ''' measures how "compact" the shape is (i.e., how tightly packed its area is relative to its perimeter)'''

# def get_compactness(image):
    
#     #convert color image to gray to enable us to measure the lesion area
#     mask = color.rgb2gray(image)
#     #computes the total number of 1's in the mask
#     area = np.sum(image)
#     '''Creates a structuring element (a disk of radius 3) for erosion.
#        Used to define how much the image should be eroded spatially.'''
#     struct_el = morphology.disk(3)
#     #keeps only the core (shrinks the shape inward)
#     mask_eroded = morphology.binary_erosion(mask, struct_el)
#     '''Subtracts the eroded mask from the original to get just the edges.
#         Sums those edge pixels to get an estimate of the perimeter.'''
#     gray = color.rgb2gray(mask)
#     try:
#         threshold = threshold_otsu(gray)    #binarizing the grayscale image using Otsu's method
#         mask = gray > threshold
#     except ValueError:
#         mask = gray > 30
#     area = np.sum(mask)

#     struct_el = morphology.disk(3)
#     mask_eroded = morphology.binary_erosion(mask, struct_el)
#     perimeter = np.sum(np.logical_xor(mask, mask_eroded))

#     return perimeter**2 / (4 * np.pi * area)










from skimage import color, morphology
from skimage.filters import threshold_otsu
import numpy as np

def get_compactness(image):
    # Convert to grayscale
    gray = color.rgb2gray(image)

    # Threshold to create binary mask
    try:
        threshold = threshold_otsu(gray)
        mask = gray > threshold
    except ValueError:
        mask = gray > 30

    area = np.sum(mask)

    if area == 0:
        return 0.0

    struct_el = morphology.disk(3)
    mask_eroded = morphology.binary_erosion(mask, struct_el)
    perimeter = np.sum(np.logical_xor(mask, mask_eroded))

    return perimeter**2 / (4 * np.pi * area)
