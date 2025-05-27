import cv2 
import numpy as np
def measure_pigment_network(img_id):
    
    """General notes:
    BGR = Blue, Green and Red color channel order.
    - It has a bit depth of 8 which means that each chanel does from [0->(2^8-1)] aka [0->255].
    - Default color space in OpenCV (unlike RGB used in most other libraries)
    LAB= lightness, green <-> Magenta [-128 to 127], blue <-> yellow [-128 to 127].
    """
    # coverts the image from BGR to LAB
    lab_image = cv2.cvtColor(img_id, cv2.COLOR_BGR2LAB)
    # extract L channel, the lightness. Solely isolating the brightness and ignores the colour.
    l_channel, a, b = cv2.split(lab_image)
    #histogram equalization makes the light, mid and dark coloured pixels amplified, which increases the contrast and makes networks easier to discover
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
