import os
import cv2
import numpy as np

class HAIR:

    def __init__(self, input_folder):
        self.input=input_folder

    @staticmethod
    def removeHair(img_org, kernel_size=25, threshold=10, radius=4):
        # Convert input (PIL or numpy) to numpy RGB if needed
        img_rgb = np.array(img_org) if not isinstance(img_org, np.ndarray) else img_org
        
        # Convert RGB to BGR for OpenCV
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        
        # Convert BGR to grayscale properly
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (kernel_size, kernel_size))

        blackhat = cv2.morphologyEx(img_gray, cv2.MORPH_BLACKHAT, kernel)
        tophat = cv2.morphologyEx(img_gray, cv2.MORPH_TOPHAT, kernel)

        combined = cv2.max(blackhat, tophat)

        _, thresh = cv2.threshold(combined, threshold, 255, cv2.THRESH_BINARY)

        # Use img_bgr here (the correct numpy array)
        img_out = cv2.inpaint(img_bgr, thresh, radius, cv2.INPAINT_TELEA)

        # Optionally convert output back to RGB if you want consistency with input format
        img_out_rgb = cv2.cvtColor(img_out, cv2.COLOR_BGR2RGB)

        return blackhat, tophat, thresh, img_out_rgb

    @staticmethod
    def hair_extraction(image):

        try:
    # Remove hair
            _, _, _, img_out = HAIR.removeHair(image)
            return img_out
        except Exception as e:
            print(f"Error in hair extraction: {e}")
            return None