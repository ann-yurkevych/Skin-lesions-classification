from PIL import Image
import os

# Define input and output folders
path_to_input_folder = ""
path_to_output_folder = ""
input_folder = path_to_input_folder
output_folder = path_to_output_folder
target_size = (224, 224)


# Resize all PNG images in the input folder
for filename in os.listdir(input_folder):
    if filename.lower().endswith('.png'):
        img_path = os.path.join(input_folder, filename)

        try:
            img = Image.open(img_path).convert('RGB')  # Open and convert to RGB
            img_resized = img.resize(target_size)      # Resize
            img_resized.save(os.path.join(output_folder, filename))  # Save
        except Exception as e:
            print(f"Failed to process {filename}: {e}")
