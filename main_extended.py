from util.img_util import ImageDataLoader
from util.classifier import LogisticClassifier
from util.resize_images import ImageResizer
from util.inpaint_util import HAIR
import pandas as pd
import numpy as np
from PIL import Image
from util.get_compactness import get_compactness
from util.get_multicolor_rate import get_multicolor_rate
from util.mean_assimetry import mean_asymmetry
from util.measure_pigment_network import measure_pigment_network
from util.measure_irregular_pigmentation import measure_irregular_pigmentation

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
        resized.show()
        compact=get_compactness(hairless)
        assymetry=mean_asymmetry(hairless)
        multicolor=get_multicolor_rate(hairless)
        pigmentation_network = measure_pigment_network(hairless)
        irregular_pigmentation = measure_irregular_pigmentation(hairless)
        results.append({
            "IMG_ID" : filename,
            "Compactness" :compact,
            "Mean_Assymetry" : assymetry,
            "Multicolor_rate" : multicolor,
            "Pigment_network" : pigmentation_network,
            "Irregular_pigmentation" : irregular_pigmentation
        })
    except Exception as e:
        print(f"Error processing {filename}: {e}")

data=pd.DataFrame(results) # converts the list results into a pandas DataFrame 



      