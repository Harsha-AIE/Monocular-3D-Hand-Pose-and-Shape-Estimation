# dataset.py  — Project 4 - FreiHAND dataset loader

# Import os module for file path operations
import os
# Import json module for loading JSON annotation files
import json
# Import OpenCV for image reading and processing
import cv2
# Import PyTorch for tensor operations
import torch
# Import Dataset base class from PyTorch for creating custom data loaders
from torch.utils.data import Dataset


# Define FreiHAND dataset class that inherits from PyTorch Dataset
class FreiHANDDataset(Dataset):
    # Docstring describing the dataset structure and format
    """
    Loads FreiHAND training images and MANO pose parameters.

    Expected directory structure:
    data_root/
        rgb/               ← Image files: 00000000.jpg, 00000001.jpg, ...
        training_mano.json ← List of MANO pose annotations per sample
    """

    # Initialize the dataset with paths and maximum sample limit
    def __init__(self, data_root: str, max_samples: int = None):
        # Construct path to directory containing RGB images
        self.img_dir = os.path.join(data_root, "rgb")

        # Open and load the MANO pose annotation JSON file
        with open(os.path.join(data_root, "training_mano.json"), "r") as f:
            # Parse JSON and store all MANO pose data
            self.mano_data = json.load(f)

        # Get total number of samples from annotation list length
        self.num_samples = len(self.mano_data)
        # If max_samples specified, limit dataset to that size
        if max_samples is not None:
            # Use the smaller of actual size or max_samples limit
            self.num_samples = min(self.num_samples, max_samples)

    # Return total number of samples in dataset (required by PyTorch)
    def __len__(self):
        # Return the number of samples
        return self.num_samples

    # Retrieve and return a single sample by index (required by PyTorch)
    def __getitem__(self, idx):
        # ========== LOAD AND PREPROCESS IMAGE ==========
        # Construct file path using zero-padded 8-digit index
        img_path = os.path.join(self.img_dir, f"{idx:08d}.jpg")
        # Read image from disk using OpenCV
        img = cv2.imread(img_path)
        # Verify image was loaded successfully, raise error if not
        if img is None:
            # Raise FileNotFoundError with the failed path
            raise FileNotFoundError(f"Image not found: {img_path}")

        # Convert image from BGR (OpenCV default) to RGB color space
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # Resize image to 224x224 pixels (standard ViT input size)
        img = cv2.resize(img, (224, 224))
        # Normalize pixel values from [0, 255] to [0, 1] range
        img = img / 255.0
        # Convert to PyTorch tensor with proper dtype and permute to CHW format
        img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1)  # (3,224,224)

        # ========== LOAD MANO POSE ANNOTATION ==========
        # Extract pose parameters (first 48 dimensions of annotation)
        # FreiHAND stores: [pose(48), ...] per sample
        pose  = torch.tensor(self.mano_data[idx][0][:48], dtype=torch.float32)
        # Create zero-filled shape vector since FreiHAND doesn't provide shape parameters
        # MANO hand model has 10 shape coefficients (PCA weights)
        shape = torch.zeros(10, dtype=torch.float32)   # FreiHAND has no betas

        # Return tuple containing image, pose parameters, and shape parameters
        return img, pose, shape