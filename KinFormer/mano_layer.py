# mano_layer.py - MANO hand model loading module for Project 4
# Import os module for file path operations and directory navigation
import os
# Import MANO class from SMPLx library for hand model handling
from smplx import MANO

# Define function to load MANO hand model and return it on the specified device
def load_mano(device, mano_model_path=None):
    # Check if MANO model path was provided as argument
    if mano_model_path is None:
        # Get the parent directory of the current project folder
        project_root = os.path.dirname(os.path.dirname(__file__))
        # Construct path to MANO model files in data directory
        mano_model_path = os.path.join(project_root, "data", "MANO", "mano_v1_2", "models")

    # Print the MANO model path being used for debugging/verification
    print("MANO model path:", mano_model_path)

    # Create and initialize MANO hand model with specified parameters
    mano = MANO(
        # Path to directory containing MANO model parameter files
        model_path=mano_model_path,
        # Set to True for right hand, False for left hand
        is_rhand=True,          # or False if left-hand
        # Disable PCA compression to use full 45-dim hand pose space
        use_pca=False,          # <-- IMPORTANT: turn PCA OFF
        # Number of shape coefficients (standard is 10 for hand)
        num_betas=10,
        # Don't use pre-computed flat hand mean pose
        flat_hand_mean=False,
        # Batch size setting for the model
        batch_size=1,
    # Move MANO model to the specified compute device (CPU or GPU)
    ).to(device)

    # Return the initialized MANO hand model
    return mano
