from PIL import Image
import os

class ImageResizer:
    def __init__(self, target_size=(224, 224)):
              self.target_size = target_size

    def resize_png(self,img):
        return img.resize(self.target_size)