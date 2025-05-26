import cv2
import numpy as np
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops

def measure_irregular_pigmentation(img_id): 

    # Convert to grayscale
    gray = cv2.cvtColor(img_id, cv2.COLOR_BGR2GRAY)
    
    # Binarize using Otsu's method
    threshold = threshold_otsu(gray)
    binary = gray > threshold
    
    # Label connected regions
    labeled_image = label(binary)
    
    # Create a blank mask to hold only irregular regions
    irregular_mask = np.zeros_like(gray, dtype=np.uint8)

    for region in regionprops(labeled_image):
        area = region.area
        perimeter = region.perimeter

        if perimeter == 0:
            continue

        # Compute circularity
        circularity = 4 * np.pi * (area / (perimeter ** 2))

        # Only keep irregular blobs
        if circularity < 0.6:
            for y, x in region.coords:
                irregular_mask[y, x] = 255

    # Compute percentage of area covered by irregular pigment
    total_pixels = np.prod(irregular_mask.shape)
    irregular_pixels = np.count_nonzero(irregular_mask)
    coverage_percentage = (irregular_pixels / total_pixels) * 100

    return coverage_percentage