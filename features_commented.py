
'''function that takes in:
(1) a colored image
(2) a labeled mask isolating the lesion
(3) n_clusters: the number of color clusters to use in some color-based feature 

reurns a dictionary!
 '''
def extract_features(image, mask, n_clusters=5):
    return {
        "compactness": get_compactness(mask), '''measures how compact the lesion is: calculates from binary mask'''
        "asymmetry": mean_asymmetry(mask), '''how symmetrical the lesion'''
        "multicolor_rate": get_multicolor_rate(image, mask, n=n_clusters), '''how many distinct color regions are present inside the lesion'''
        "pigment_network": measure_pigment_network(image),
        "irregular_pigmentation": measure_irregular_pigmentation(image)
    }



'''calculates shape-based features from a binary mask - specifically for lesion analysis
   contains two functions:
   (1) cut_mask(mask): crops the mask to the bounding box around the lesion
   (2) asymmetry(mask): measures horizontal and vertical asymmetry
   ()

'''

#skimage: ibrary for image proccessing
from skimage import morphology
from skimage.transform import rotate


'''function crops out empty (zero-valued) space around a binary mask, 
   isolating the smallest rectangle containing the object  '''
def cut_mask(mask):
    
    '''summing each column and row in the mask
       gives us info on which rows/columns are non-zero, i.e., part of the lesion'''
    col_sums = np.sum(mask, axis=0)
    row_sums = np.sum(mask, axis=1)

   #find indices of columns that are non zero
    active_cols = []
    for index, col_sum in enumerate(col_sums):
        if col_sum != 0:
            active_cols.append(index)

   #similarly, do the same with columns
    active_rows = []
    for index, row_sum in enumerate(row_sums):
        if row_sum != 0:
            active_rows.append(index)

    #get the extreme values for the bounding box
    col_min = active_cols[0]
    col_max = active_cols[-1]
    row_min = active_rows[0]
    row_max = active_rows[-1]

    #Extracts the rectangular region of the mask that contains the lesion
    cut_mask_ = mask[row_min:row_max+1, col_min:col_max+1]

    return cut_mask_



'''this function measures how symmetrical a shape is by comparing 
   its upper/lower and left/right halves. '''


def asymmetry(mask):
    
    #find_midpoint is ahelper function that finds the center of the rectangular mask
    #center has twocoordinates: row and column!!!
    row_mid, col_mid = find_midpoint_v1(mask)

    '''flipping lower_half vertically (up-down), and right_half horizontally (left-right),
        so that each flipped half can be compared with its opposite half for symmetry
        (1) flip lower half then compareto upper half
        (2) flip right half then compare to left half
        '''
    upper_half = mask[:ceil(row_mid), :]
    lower_half = mask[floor(row_mid):, :]
    left_half = mask[:, :ceil(col_mid)]
    right_half = mask[:, floor(col_mid):]

    flipped_lower = np.flip(lower_half, axis=0)
    flipped_right = np.flip(right_half, axis=1)

    #gives True where the halves differ, and counting those mismatches gives the asymmetry score
    #here, we use logical XOR
    #his shows non-overlapping regions - i.e., asymmetry
    hori_xor_area = np.logical_xor(upper_half, flipped_lower)
    vert_xor_area = np.logical_xor(left_half, flipped_right)

    ##Total number of pixels in the lesion
    total_pxls = np.sum(mask) 
    #Count of asymmetric pixels in horizontal and vertical directions
    hori_asymmetry_pxls = np.sum(hori_xor_area)
    vert_asymmetry_pxls = np.sum(vert_xor_area)

    '''Normalizes the asymmetry by dividing the total asymmetric area by 2 x total lesion area.
       This gives a value between 0 (perfect symmetry) and 1 (completely asymmetric).'''
    asymmetry_score = (hori_asymmetry_pxls + vert_asymmetry_pxls) / (total_pxls * 2)

    return round(asymmetry_score, 4)



'''function finds the midpoint of an image/mask:
    
    (1) image.shape[0]: height (rows)
    (2) image.shape[1]: width (columns)

    It returns the coordinates of the center point, which are later used to divide the image into halves for symmetry checking.
'''
def find_midpoint_v1(image):
    
    row_mid = image.shape[0] / 2
    col_mid = image.shape[1] / 2
    return row_mid, col_mid

from math import sqrt, floor, ceil, nan, pi



'''
    rotation_asymmetry function computes rotational asymmetry by rotating the lesion mask and checking its symmetry at different angles.

    n: number of angles (e.g. n=4 gives angles 0°, 22.5°, 45°, 67.5°).

    rotate(mask, degrees): rotates the mask by a given angle

    cut_mask(...): crops the mask to the tightest bounding box of the lesion to avoid unnecessary empty space

    asymmetry(...): calculates horizontal and vertical asymmetry
'''
def rotation_asymmetry(mask, n: int):

    asymmetry_scores = {}

    for i in range(n):

        degrees = 90 * i / n

        rotated_mask = rotate(mask, degrees)
        cutted_mask = cut_mask(rotated_mask)

        asymmetry_scores[degrees] = asymmetry(cutted_mask)

    return asymmetry_scores




# Used in get_multicolor_rate (color analysis)
'''This function identifies the most common colors in a segmented image
'''
#OpenCV library for image processing and drawing rectangles
import cv2
import numpy as np
from skimage.transform import resize
#KMeans used for clustering pixel colors
from sklearn.cluster import KMeans



'''This is a helper function computes dominant colors (RGB) and creates a color bar visualization
'''
def get_com_col(cluster, centroids):
    #List to store final dominant color RGB values
    com_col_list = []
    #Builds a histogram of how many pixels fall into each cluster (color)
    labels = np.arange(0, len(np.unique(cluster.labels_)) + 1)
    (hist, _) = np.histogram(cluster.labels_, bins=labels)
    
    hist = hist.astype("float")
    #normalize the histogram so it represents percentage per color
    hist /= hist.sum()

    #create a blank 50×300 image to draw color segments on
    rect = np.zeros((50, 300, 3), dtype=np.uint8)
    #pairs each centroid (color) with its percentage and sorts them by how common they are (smallest to largest)
    colors = sorted([(percent, color) for (percent, color) in zip(hist, centroids)], key= lambda x:x[0])
    start = 0
    
    for percent, color in colors:
        #loop through the sorted colors. Keep colors that cover more than 8% of the image
        if percent > 0.08:
            com_col_list.append(color)
        #calculate where the color block ends based on its percentage
        end = start + (percent * 300)
        #draw a rectangle for this color on the rect image from start to end
        cv2.rectangle(
            rect,
            (int(start), 0),
            (int(end), 50),
            color.astype("uint8").tolist(),
            -1,
        )
        #Update start position for next rectangle
        start = end
    
    '''Return:
       (1) com_col_list: list of dominant colors (as RGB centroids)
       (2) rect: the visual bar showing the proportions
    '''
    return com_col_list

'''EXTRA: FOR US:

    EXTRACT DOMINANT COLORS AND GET THE VISUAL BAR:

   common_colors, color_bar = get_com_col(cluster, centroids)
    
   Display the visualized color bar using matplotlib:

   plt.imshow(color_bar)
   plt.axis("off")
   plt.title("Dominant Colors (>8%)")
   plt.show()
'''



#______________________________________
# Used for measure_irregular_pigmentation
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
#________________________________________



''' measures how "compact" the shape is (i.e., how tightly packed its area is relative to its perimeter)'''

def get_compactness(mask):
    #computes the total no. of 1's in the mask
    area = np.sum(mask)
    '''Creates a structuring element (a disk of radius 3) for erosion.
       Used to define how much the image should be eroded spatially.'''
    struct_el = morphology.disk(3)
    #keeps only the core (shrinks the shape inward)
    mask_eroded = morphology.binary_erosion(mask, struct_el)
    
    '''Subtracts the eroded mask from the original to get just the edges.
        Sums those edge pixels to get an estimate of the perimeter.'''
    perimeter = np.sum(mask - mask_eroded)

    return perimeter**2 / (4 * np.pi * area)




''' Measures how symmetric the shape is, by rotating it multiple times and averaging asymmetry scores:
    Calls another function (defined elsewhere) that rotates the mask n times.
    At each rotation, it compares the shape to its flipped versions and calculates an asymmetry score.
    Returns a dictionary like:
        {0°: 0.12, 3°: 0.13, ..., 87°: 0.10}
'''

def mean_asymmetry(mask, rotations = 30):
    
    asymmetry_scores = rotation_asymmetry(mask, rotations)
    #averages the values from all rotation asymmetry scores
    mean_score = sum(asymmetry_scores.values()) / len(asymmetry_scores)

    return mean_score 



'''get_multicolor_rate functioncomputes a color diversity feature (multicolor rate) within a masked area of an image

    (1) applies the mask to extract relevant pixels
    (2) clusters the colors using K-Means to find dominant colors
    (3) measures the maximum Euclidean distance between dominant color pairs in RGB space '''

def get_multicolor_rate(im, mask, n):
    #Downsamples the image and mask by a factor of 4 to reduce computation
    #anti_aliasing=True ensures smooth resizing (avoids jagged edges)
    #This is a preprocessing step to make KMeans faster
    im = resize(im, (im.shape[0] // 4, im.shape[1] // 4), anti_aliasing=True)
    mask = resize(
        mask, (mask.shape[0] // 4, mask.shape[1] // 4), anti_aliasing=True
    )
    im2 = im.copy()
    #Sets all pixels outside the mask to black [0, 0, 0]
    im2[mask == 0] = 0

    columns = im.shape[0]
    rows = im.shape[1]
    col_list = []
    for i in range(columns):
        for j in range(rows):
            if mask[i][j] != 0:
               # Adds the corresponding RGB pixel from im2 to col_list.
                # Multiplies by 256 because the resized image is in float range [0, 1]; this converts it to [0, 255]
                col_list.append(im2[i][j] * 256)
    
    #If the region is empty (nothing in the mask), return an empty string
    if len(col_list) == 0:
        return ""

    #Applies KMeans clustering to group colors into n clusters.
    #n_init=10 runs KMeans 10 times to improve stability
    cluster = KMeans(n_clusters=n, n_init=10).fit(col_list)
    #Extracts the most common dominant colors from the clusters (those occupying more than 8% of the area)
    #get_com_col() returns a list of RGB color centroids (e.g., [[200, 120, 90], [100, 80, 200], ...])
    com_col_list = get_com_col(cluster, cluster.cluster_centers_)

    # if there are 1 or 0 dominant colors, there's no diversity — return an empty string
    dist_list = []
    m = len(com_col_list)

    if m <= 1:
        return ""
    #terates through the dominant colors in consecutive pairs
    for i in range(0, m - 1):
        j = i + 1
        col_1 = com_col_list[i]
        col_2 = com_col_list[j]
        #computes the Euclidean distance between two RGB colors
        #this quantifies how different the colors are in RGB space
        dist_list.append(
            np.sqrt(
                (col_1[0] - col_2[0]) ** 2
                + (col_1[1] - col_2[1]) ** 2
                + (col_1[2] - col_2[2]) ** 2
            )
        )
    #Returns the maximum color distance among all dominant colors
    #This represents the most extreme color contrast in the lesion
    return np.max(dist_list)


###clinical features

def measure_pigment_network(image):

    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, _, _ = cv2.split(lab_image)

    enhanced_l_channel = cv2.equalizeHist(l_channel)
    _, binary_mask = cv2.threshold(enhanced_l_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    total_pixels = np.prod(binary_mask.shape[:2])
    pigment_pixels = np.count_nonzero(binary_mask)
    coverage_percentage = (pigment_pixels / total_pixels) * 100

    return coverage_percentage

def measure_irregular_pigmentation(image):
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    threshold = threshold_otsu(gray)
    binary = gray > threshold
    labeled_image = label(binary)

    min_rows, min_cols, max_rows, max_cols = [], [], [], []

    for region in regionprops(labeled_image):
        area = region.area
        perimeter = region.perimeter

        if perimeter == 0:
            continue

        circularity = 4 * np.pi * (area / (perimeter ** 2))

        if circularity < 0.6:
            min_row, min_col, max_row, max_col = region.bbox
            min_rows.append(min_row)
            min_cols.append(min_col)
            max_rows.append(max_row)
            max_cols.append(max_col)

    _, binary_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    total_pixels = np.prod(binary_mask.shape[:2])
    irregular_pixels = np.count_nonzero(binary_mask)
    coverage_percentage = (irregular_pixels / total_pixels) * 100

    return coverage_percentage
