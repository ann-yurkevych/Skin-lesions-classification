from PIL import Image
import os

def resize_images(input_folder, output_folder, target_size=(224, 224)):
    """
    Resizes all PNG images in the input folder to the specified target size,
    converts them to RGB, and saves them to the output folder.

    """
    os.makedirs(output_folder, exist_ok=True)  # Create output folder if it doesn't exist

    for filename in os.listdir(input_folder):
        if filename.lower().endswith('.png'):
            img_path = os.path.join(input_folder, filename)

            try:
                img = Image.open(img_path).convert('RGB')  # Open and convert to RGB
                img_resized = img.resize(target_size)      # Resize
                img_resized.save(os.path.join(output_folder, filename))  # Save
            except Exception as e:
                print(f"Failed to process {filename}: {e}")
