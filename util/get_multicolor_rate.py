import numpy as np
import cv2
from scipy.stats import entropy

def get_multicolor_rate(image):
    # Convert to Lab
    lab = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2LAB)
    a = lab[:, :, 1]
    b = lab[:, :, 2]

    # Focus on lesion: Mask low-lightness (L channel)
    l_channel = lab[:, :, 0]
    lesion_mask = l_channel < 200  # heuristic

    # Apply mask
    a_values = a[lesion_mask].flatten()
    b_values = b[lesion_mask].flatten()

    if len(a_values) < 10 or len(b_values) < 10:
        return 0.0  # avoid instability

    # Histograms with more bins
    hist_a, _ = np.histogram(a_values, bins=32, range=(0, 255), density=True)
    hist_b, _ = np.histogram(b_values, bins=32, range=(0, 255), density=True)

    # Entropy as diversity score
    entropy_a = entropy(hist_a + 1e-10)
    entropy_b = entropy(hist_b + 1e-10)

    return (entropy_a + entropy_b) / 2
