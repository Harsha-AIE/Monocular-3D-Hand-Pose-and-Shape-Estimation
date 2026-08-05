# Import os module for file path operations
import os
# Import json module to read/write JSON data
import json
# Import OpenCV for image processing tasks
import cv2
# Import PyTorch for tensor operations and deep learning
import torch
# Import Dataset base class from PyTorch data utilities for creating custom datasets
from torch.utils.data import Dataset


# Define custom dataset class that inherits from PyTorch Dataset
class FreiHANDDataset(Dataset):
    # Initialize the dataset with data root path and optional max sample limit
    def __init__(self, data_root, max_samples=None):
        # Construct path to RGB images directory
        self.img_dir = os.path.join(data_root, "rgb")

        # Open and load MANO hand pose annotations from JSON file
        with open(os.path.join(data_root, "training_mano.json"), "r") as f:
            # Parse JSON file and store MANO pose data
            self.mano_data = json.load(f)

        # Get total number of samples in the dataset
        self.num_samples = len(self.mano_data)
        # If max_samples is specified, limit the dataset size to that value
        if max_samples is not None:
            # Use smaller of the actual size or max_samples limit
            self.num_samples = min(self.num_samples, max_samples)

    # Return the total number of samples in dataset (required method)
    def __len__(self):
        # Return the number of samples
        return self.num_samples

    # Retrieve a single sample by index (required method)
    def __getitem__(self, idx):
        # ============ LOAD AND PREPROCESS IMAGE ============
        # Construct file path for the image with zero-padded index
        img_path = os.path.join(self.img_dir, f"{idx:08d}.jpg")
        # Read image from file using OpenCV
        img = cv2.imread(img_path)
        # Check if image was successfully loaded, raise error if not
        if img is None:
            # Raise error with the path that failed to load
            raise FileNotFoundError(img_path)

        # Convert image color space from BGR (OpenCV default) to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # Resize image to 224x224 pixels (standard size for ViT models)
        img = cv2.resize(img, (224, 224))
        # Normalize pixel values to [0, 1] range by dividing by 255
        img = img / 255.0
        # Convert numpy array to PyTorch tensor and permute dimensions from HWC to CHW
        img = torch.tensor(img).permute(2, 0, 1).float()

        # ============ LOAD MANO HAND POSE ANNOTATION ============
        # Get MANO annotation entry for this sample
        mano_entry = self.mano_data[idx]

        # Extract first 48 dimensions of pose (3 global orient + 45 hand pose PCA coefficients)
        # FreiHAND stores pose as a list, not dictionary
        pose = torch.tensor(mano_entry[0][:48]).float()

        # Create zero-filled shape vector since FreiHAND doesn't provide reliable shape parameters
        # Shape vector has 10 dimensions (MANO shape PCA coefficients)
        shape = torch.zeros(10)

        # Return tuple containing image tensor, pose tensor, and shape tensor
        return img, pose, shape
