import numpy as np
import cv2
from scipy.stats import entropy

def get_multicolor_rate(image):
    image_np = np.array(image)
    if image_np.ndim != 3 or image_np.shape[2] != 3:
        raise ValueError(f"Expected RGB image, got shape {image_np.shape}")

    # Convert to Lab
    lab = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2LAB)
    a = lab[:, :, 1] #extracting red-green color channels
    b = lab[:, :, 2] #extracting blue-yellow color channels

    # Focus on lesion: Mask low-lightness (L channel)
    l_channel = lab[:, :, 0] #creating a binary mask using the lightness channel
    lesion_mask = l_channel < 200  # we assume the lesions are darker than the surrounding skin(trial and error)

    # Apply mask
    a_values = a[lesion_mask].flatten() #extracts "a" values from the lesion
    b_values = b[lesion_mask].flatten() #extracts "b" values from the lesion

    if len(a_values) < 10 or len(b_values) < 10:    #in case a lesion is too small, we return 0 to avoid instability
        return 0.0  # avoid instability

    # Histograms with more bins=>better color variation(32 channels instead of 2/4)
    hist_a, _ = np.histogram(a_values, bins=32, range=(0, 255), density=True)
    hist_b, _ = np.histogram(b_values, bins=32, range=(0, 255), density=True)

    # Entropy as diversity score
    entropy_a = entropy(hist_a + 1e-10) #measuring color diversity, the higher the entropy, the more diverse
    entropy_b = entropy(hist_b + 1e-10) #+1e-10 makes sure we avoid log(0) issues

    return (entropy_a + entropy_b) / 2 #return average of a and b channel diversity, giving our multicolor score
