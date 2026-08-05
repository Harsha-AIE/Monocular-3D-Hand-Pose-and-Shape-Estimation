# Import NumPy for numerical operations
import numpy as np

# Define function to normalize image pixel values to [0, 1] range
def normalize_image(img):
    # Divide image by 255 to convert from [0, 255] to [0, 1] range
    return img / 255.0
