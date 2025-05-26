from util.img_util import ImageDataLoader
from util.classifier import LogisticClassifier
from util.inpaint_util import removeHair
from util.inpaint_util import resize_images
#some more imports probably i just don't know how they work yet?

#insert your input folder
input_folder=

loader = ImageDataLoader(input_folder)

results=[]

for filename, rgb_img in loader:
    print("Running functions on:", filename)
    try:
        
        hairless=removeHair(resize_images(rgb_img))
        compact=get_compactness(hairless)
        assymetry=mean_assimetry(hairless)
        multicolor=get_multicolor_rate(hairless)
        
        results.append({
            "IMG_ID" : filename,
            "Compactness" :compact,
            "Mean_Assymetry" : assymetry,
            "Multicolor_rate" : multicolor
        })
    except Exception as e:
        print(f"Error processing {filename}: {e}")

data=pd.DataFrame(results)


      