# Import SMPLx library for MANO hand model loading and manipulation
import smplx

# Define function to load and initialize the MANO hand model on specified device
def load_mano(device, mano_model_path):
    # Create MANO hand model with specified configuration
    mano = smplx.create(
        # Path to the directory containing MANO model files
        model_path=mano_model_path,
        # Specify we want the MANO hand model (not body model)
        model_type='mano',
        # Disable PCA compression to use full pose space
        use_pca=False,
        # Don't use flat hand mean initialization
        flat_hand_mean=False,
        # Model for right hand (set True for left hand)
        is_rhand=True
    # Move model to specified device (CPU or GPU)
    ).to(device)

    # Return the initialized MANO model
    return mano
