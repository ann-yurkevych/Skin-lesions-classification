# Used for measure_pigment_network as well as in measure_irregular_pigmentation
import cv2 # OpenCV for image processing
import numpy as np # Numpy for making matricies and for masks

# Used for measure_irregular_pigmentation
from skimage.filters import threshold_otsu # We use the Otsu method for thresholding
from skimage.measure import label, regionprops # We use lae and regioprops for region-based shape analysis.



def measure_pigment_network(image):

    """General notes:
    BGR = Blue, Green and Red color channel order.
    - It has a bit depth of 8 which means that each chanel does from [0->(2^8-1)] aka [0->255].
    - Default color space in OpenCV (unlike RGB used in most other libraries)
    LAB= lightness, green <-> Magenta [-128 to 127], blue <-> yellow [-128 to 127].
    """
    # coverts the image from BGR to LAB
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB) 
    # Extract L channel, the lightness. Solely isolateing the brightness and ignores the colour.
    l_channel, _, _ = cv2.split(lab_image) 
    #Histogram equalization makes the light, mid and dark coloured pixels amplified, which increases the contrast and makes networks easier to discover.
    enhanced_l_channel = cv2.equalizeHist(l_channel) 

    # Automatically binarize the images, makes a mask, where pixels in the network becomes 1 and white, pixels not in the network becomes background = 0 and black.
    _, binary_mask = cv2.threshold(enhanced_l_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU) 

    #binary_mask.shape[:2] gives you the (height, width) of the image. np.prod(...) multiplies them to get the total number of pixels in the image.
    total_pixels = np.prod(binary_mask.shape[:2])
    # counts how many pixels are non-zero (i.e. 255, which represents white in your binary mask). These are the pixels that have been classified as "pigment network present".
    pigment_pixels = np.count_nonzero(binary_mask) 
    # Calculate the percentage of pixels marked as pigment network. This is your clinical score.
    coverage_percentage = (pigment_pixels / total_pixels) * 100

    return coverage_percentage

def measure_irregular_pigmentation(image):
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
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