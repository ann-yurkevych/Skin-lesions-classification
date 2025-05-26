from PIL import Image
import os

class ImageResizer:
    def __init__(self, input_folder, output_folder, target_size=(224, 224)):
        """
        Initializes the ImageResizer with folder paths and target image size.

        Args:
            input_folder (str): Path to the folder with input images.
            output_folder (str): Path to the folder where resized images will be saved.
            target_size (tuple): Desired image size in (width, height).
        """
        self.input_folder = input_folder
        self.output_folder = output_folder
        self.target_size = target_size
        os.makedirs(self.output_folder, exist_ok=True)

    def resize_all_pngs(self):
        """
        Resizes all PNG images from the input folder to the target size,
        converts them to RGB, and saves them to the output folder.
        """
        for filename in os.listdir(self.input_folder):
            if filename.lower().endswith('.png'):
                img_path = os.path.join(self.input_folder, filename)

                try:
                    img = Image.open(img_path).convert('RGB')  # Convert to RGB
                    img_resized = img.resize(self.target_size)  # Resize
                    img_resized.save(os.path.join(self.output_folder, filename))  # Save
                except Exception as e:
                    print(f"Failed to process {filename}: {e}")
