# utils.py  — Project 4 - Utility functions for image preprocessing

# Import NumPy for numerical array operations
import numpy as np


# Define function to normalize image pixel values to standard [0, 1] range
def normalize_image(img: np.ndarray) -> np.ndarray:
    # Docstring: Convert unsigned 8-bit integer image [0,255] to float [0,1]
    """Scale uint8 image [0,255] to float [0,1]."""
    # Divide all pixel values by 255 to normalize to [0, 1] range
    return img / 255.0