import numpy as np
from sklearn.cluster import KMeans
from skimage.transform import resize
def get_multicolor_rate(image, n=3):

    im = image / 255.0 if image.max() > 1 else image

    gray = np.mean(im, axis=2)
    mask = gray > 0.05

    # Resize both image and mask to the same smaller shape for speed
    target_shape = (im.shape[0] // 16, im.shape[1] // 16)
    im_small = resize(im, target_shape, anti_aliasing=True)
    mask_small = resize(mask.astype(float), target_shape, anti_aliasing=False) >= 0.5

    # Apply mask to image pixels (vectorized)
    masked_pixels = im_small[mask_small]  # shape (N, 3)

    if masked_pixels.size == 0:
        return None

    # Scale to 0-255 for clustering
    col_list = masked_pixels * 255

    # KMeans clustering
    cluster = KMeans(n_clusters=n, n_init=10).fit(col_list)

    # Compute common colors over threshold
    com_col_list = get_com_col(cluster, cluster.cluster_centers_)

    if len(com_col_list) <= 1:
        return None

    # Compute distances between consecutive colors
    dist_list = np.linalg.norm(np.diff(com_col_list, axis=0), axis=1)

    return np.max(dist_list)

def get_com_col(cluster, centroids, threshold=0.08):
    # Histogram of labels
    labels = np.unique(cluster.labels_)
    hist, _ = np.histogram(cluster.labels_, bins=np.append(labels, labels[-1]+1))
    hist = hist.astype(float) / hist.sum()

    # Filter colors with histogram fraction > threshold
    filtered_colors = [centroids[i] for i, freq in enumerate(hist) if freq > threshold]

    return filtered_colors
