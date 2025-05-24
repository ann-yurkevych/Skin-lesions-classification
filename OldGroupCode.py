# import os
# import cv2
# import matplotlib.pyplot as plt
# import pandas as pd
# from util.img_util import readImageFile, saveImageFile, ImageDataLoader
# from util.inpaint_util import removeHair
# from PIL import Image
# from tqdm import tqdm 


    # change the following paths according to your setup

    #csv_path = './data-student.csv' #Dont really need this rn
#____________________keep
# def hair_extraction(data_dir, save_dir):
#     os.makedirs(save_dir, exist_ok=True)
#________________________________
    # read CSV file to get the image data
    #df = pd.read_csv(csv_path, delimiter=',')

    # filtering data according to group_id
    #image_paths = df[df['Group_ID'] == group_id]['File_ID'].values
    # manually specify 6 image filenames
    # image_paths = [
    #     'PAT_27_38_240.png',
    #     'PAT_160_249_76.png',
    #     'PAT_471_909_394.png',
    #     'PAT_852_1629_265.png',
    #     'PAT_532_3216_633.png'
    # ]
    # create the dataloader class and use it for iteration
    # for file_name, img_rgb, img_gray in ImageDataLoader(image_paths=data_dir, directory=data_dir, transform=None):
    #     # create a folder for each file_name inside save_dir
    #     image_save_dir = os.path.join(save_dir, file_name[:-4])
    #     if not os.path.exists(image_save_dir):
    #         os.makedirs(image_save_dir)
#__________________keep_________
    # for filename in tqdm(os.listdir(data_dir)):
    #         if filename.lower().endswith('.png'):
    #             img_path = os.path.join(data_dir, filename)

    #             try:
    #                 img_rgb = Image.open(img_path).convert('RGB')  # Open and convert to RGB
    #                 img_gray = img_rgb.convert('L')

                
    #                 # apply hair removal (Added the tophat)
    #                 blackhat,tophat, thresh, img_out = removeHair(img_rgb, img_gray)
    #             except:
    #                 print('not good, no no')

#______________________________keep
# data_dir = r"C:\Users\maleneck\OneDrive - ITU\Semester 2\PDS\Final project personal\x-rayTetraCode.py\data\images\resized_imgs"
# save_dir = r"C:\Users\maleneck\OneDrive - ITU\Semester 2\PDS\Final project personal\x-rayTetraCode.py\data\images\resized_imgs\removed_hair_img"

# hair_extraction(data_dir,save_dir)
#_________________________keep



    # list of images and titles
    # images = [img_rgb, img_gray, blackhat, thresh, img_out]
    # titles = ["Original Image", "Grayscale Image", "BlackHat Image", "Thresholded Mask", "Inpainted Image"]
    # images = [img_rgb, img_gray, blackhat, tophat, thresh, img_out]
    # titles = ["Original Image", "Grayscale Image", "BlackHat Image", "TopHat Image", "Thresholded Mask", "Inpainted Image"]



    # for (image, title) in zip(images, titles):
    #     # save the processed image into its folder
    #     saveImageFile(image, os.path.join(image_save_dir, f"{title.replace(' ', '_').lower()}.png"))
#____________________________________New start
import numpy as np
import os
import cv2
from tqdm import tqdm
from util.inpaint_util import removeHair
from util.img_util import saveImageFile  # assumes this works with NumPy arrays

def hair_extraction(data_dir, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    for filename in tqdm(os.listdir(data_dir)):
        if filename.lower().endswith('.png'):
            img_path = os.path.join(data_dir, filename)

            try:
                # Read and prepare image
                img_bgr = cv2.imread(img_path)
                if img_bgr is None:
                    raise ValueError("Could not read image.")

                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

                # Hair removal
                _, _, _, img_out = removeHair(img_rgb, img_gray)

                # Save only the final inpainted image
                save_path = os.path.join(save_dir, filename)
                saveImageFile(img_out, save_path)

            except Exception as e:
                print(f"Error processing {filename}: {e}")


data_dir = r"C:\Users\maleneck\OneDrive - ITU\Semester 2\PDS\Final project personal\x-rayTetraCode.py\data\images\resized_imgs"
save_dir = r"C:\Users\maleneck\OneDrive - ITU\Semester 2\PDS\Final project personal\x-rayTetraCode.py\data\images\resized_imgs\removed_hair_img"

hair_extraction(data_dir,save_dir)
