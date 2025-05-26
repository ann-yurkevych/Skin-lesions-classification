from util.img_util import ImageDataLoader
from util.classifier import LogisticClassifier
from util.resize_images import ImageResizer
from util.inpaint_util import HAIR
import pandas as pd
from PIL import Image
from util.get_compactness import get_compactness
from util.get_multicolor_rate import get_multicolor_rate
from util.mean_assimetry import mean_asymmetry
#some more imports probably i just don't know how they work yet?

#insert your input folder
input_folder=r"D:\egyetem\projects_in_ds\2025-FYP-groupX-ray-Tetra\testdata"

loader = ImageDataLoader(input_folder)
resizer = ImageResizer(target_size=(224, 224))  
results=[]

for filename, rgb_img, _ in loader:
    try:
        rgb_img_pil = Image.fromarray(rgb_img)   
        resized = resizer.resize_png(rgb_img_pil)      
        hairless=HAIR.hair_extraction(resized)
    
        compact=get_compactness(hairless)
        assymetry=mean_asymmetry(hairless)
        print('yippe?')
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


      