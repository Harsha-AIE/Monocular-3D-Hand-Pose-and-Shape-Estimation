# Import os module for file and directory operations
import os
# Import glob module for finding files matching patterns
import glob
# Import argparse for command-line argument parsing
import argparse
# Import PyTorch for machine learning framework
import torch
# Import PyTorch neural network modules
import torch.nn as nn
# Import NumPy for numerical computations
import numpy as np
# Import tqdm for progress bar visualization during training
from tqdm import tqdm
# Import DataLoader and random_split for data handling
from torch.utils.data import DataLoader, random_split
# Import automatic mixed precision utilities for efficient training
from torch.cuda.amp import GradScaler, autocast

# Import custom FreiHAND dataset class
from dataset import FreiHANDDataset
# Import the MANO parameter regressor model
from hamer_model import MANORegressor
# Import MANO hand model loading function
from mano_layer import load_mano


# ========================================
# EVALUATION METRIC - PA-MPJPE
# ========================================
# Define function to compute Procrustes Aligned Mean Per Joint Position Error
def compute_pa_mpjpe(pred, gt):
    # Get batch size from predictions
    B = pred.shape[0]
    # Initialize list to store errors for each sample
    errors = []

    # Iterate through each sample in the batch
    for b in range(B):
        # Convert prediction to numpy array and move to CPU
        X = pred[b].cpu().numpy()
        # Convert ground truth to numpy array and move to CPU
        Y = gt[b].cpu().numpy()

        # Calculate mean of predicted points
        muX = X.mean(0)
        # Calculate mean of ground truth points
        muY = Y.mean(0)

        # Center predicted points by subtracting mean
        X0 = X - muX
        # Center ground truth points by subtracting mean
        Y0 = Y - muY

        # Compute Singular Value Decomposition for optimal alignment
        U, s, Vt = np.linalg.svd(X0.T @ Y0)
        # Calculate rotation matrix from SVD components
        R = U @ Vt

        # Apply rotation to align predictions with ground truth
        X_aligned = X0 @ R
        # Compute mean squared error after alignment
        error = np.sqrt(((X_aligned - Y0) ** 2).sum(axis=1)).mean()
        # Add error to list
        errors.append(error)

    # Return average error across all samples in batch
    return np.mean(errors)


# ========================================
# MAIN TRAINING LOOP
# ========================================
# Define main training function that takes command-line arguments
def train(args):

    # Select GPU if available, otherwise use CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Print which device is being used
    print("Using device:", device)

    # ========== DATASET SETUP ==========
    # Create FreiHAND dataset with specified root path and sample limit
    full_dataset = FreiHANDDataset(
        # Path to dataset root directory
        data_root=args.data_root,
        # Maximum number of samples to load
        max_samples=args.max_samples
    )

    # Calculate validation set size as 10% of total
    val_size = int(0.1 * len(full_dataset))
    # Calculate training set size as remaining 90%
    train_size = len(full_dataset) - val_size

    # Split dataset into training and validation sets
    train_dataset, val_dataset = random_split(
        # Dataset to split
        full_dataset,
        # Sizes for train and val splits
        [train_size, val_size]
    )

    # Create DataLoader for training set with shuffling
    train_loader = DataLoader(
        # Dataset to load from
        train_dataset,
        # Number of samples per batch
        batch_size=1,
        # Shuffle samples for better training
        shuffle=True,
        # Number of worker processes for data loading
        num_workers=0,
        # Keep data in pinned memory for faster GPU transfer
        pin_memory=True
    )

    # Create DataLoader for validation set without shuffling
    val_loader = DataLoader(
        # Dataset to load from
        val_dataset,
        # Number of samples per batch
        batch_size=1,
        # Don't shuffle validation data
        shuffle=False,
        # Number of worker processes for data loading
        num_workers=0
    )

    # Print dataset split statistics
    print("Train samples:", len(train_dataset))
    # Print validation set size
    print("Val samples:", len(val_dataset))

    # ========== MODEL SETUP ==========
    # Create MANO parameter regressor model and move to device
    model = MANORegressor().to(device)
    # Create Adam optimizer with learning rate 1e-4
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    # Create gradient scaler for mixed precision training
    scaler = GradScaler()

    # Load MANO hand model for forward kinematics
    mano = load_mano(
        # Move MANO to same device as model
        device=device,
        # Path to MANO model files
        mano_model_path="data/MANO/mano_v1_2/models"
    )

    # ========== CHECKPOINT MANAGEMENT ==========
    # Directory to save training checkpoints
    checkpoint_dir = "hamer_epoch"
    # Create checkpoint directory if it doesn't exist
    os.makedirs(checkpoint_dir, exist_ok=True)

    # ========== AUTO-RESUME FROM CHECKPOINT ==========
    # Initialize starting epoch to 0
    start_epoch = 0
    # Find all checkpoint files in directory
    checkpoint_files = glob.glob(os.path.join(checkpoint_dir, "*.pth"))

    # If checkpoint files exist, resume from the most recent one
    if checkpoint_files:
        # Find the most recently modified checkpoint file
        latest_ckpt = max(checkpoint_files, key=os.path.getctime)
        # Print which checkpoint we're resuming from
        print("Resuming from:", latest_ckpt)

        # Load checkpoint file
        checkpoint = torch.load(latest_ckpt, map_location=device)
        # Restore model weights from checkpoint
        model.load_state_dict(checkpoint["model"])
        # Restore optimizer state from checkpoint
        optimizer.load_state_dict(checkpoint["optimizer"])
        # Set starting epoch to one after the saved epoch
        start_epoch = checkpoint["epoch"] + 1

    # ========== TRAINING LOOP ==========
    # Try-except to handle training interruption gracefully
    try:
        # Loop through each training epoch
        for epoch in range(start_epoch, args.epochs):

            # Set model to training mode (enables dropout, batch norm)
            model.train()
            # Reset optimizer gradients
            optimizer.zero_grad()
            # Initialize total loss counter
            total_loss = 0.0

            # Create progress bar for training batches
            progress = tqdm(train_loader, ncols=100)

            # Iterate through training batches
            for step, (img, pose_gt, shape_gt) in enumerate(progress):

                # Move image to device
                img = img.to(device)
                # Move ground truth pose to device
                pose_gt = pose_gt.to(device)
                # Move ground truth shape to device
                shape_gt = shape_gt.to(device)

                # Use automatic mixed precision for faster training
                with autocast():

                    # Forward pass through model to get predictions
                    pred = model(img)

                    # Extract predicted pose (first 48 dimensions)
                    pose_pred = pred[:, :48]
                    # Extract predicted shape (next 10 dimensions)
                    shape_pred = pred[:, 48:58]

                    # ===== COMPUTE LOSSES =====
                    # Compute pose MSE loss between prediction and ground truth
                    L_pose = ((pose_pred - pose_gt) ** 2).mean()
                    # Compute shape MSE loss between prediction and ground truth
                    L_shape = ((shape_pred - shape_gt) ** 2).mean()

                    # Extract global orientation from pose (first 3 dims)
                    global_orient = pose_pred[:, :3]
                    # Extract hand pose PCA coefficients (remaining 45 dims)
                    hand_pose = pose_pred[:, 3:]

                    # Forward pass through MANO to get predicted 3D hand mesh
                    out_pred = mano(
                        # Global hand rotation
                        global_orient=pose_pred[:, :3].float(),
                        # Hand pose PCA coefficients
                        hand_pose=pose_pred[:, 3:].float(),
                        # Hand shape PCA coefficients
                        betas=shape_pred.float()
                    )

                    # Forward pass through MANO with ground truth parameters
                    out_gt = mano(
                        # Ground truth global rotation
                        global_orient=pose_gt[:, :3].float(),
                        # Ground truth hand pose
                        hand_pose=pose_gt[:, 3:].float(),
                        # Ground truth shape
                        betas=shape_gt.float()
                    )

                    # Compute joint position error between predicted and GT
                    L_joints = torch.abs(
                        # Difference in predicted and ground truth joints
                        out_pred.joints - out_gt.joints
                        # Average over all joints and batch
                    ).mean()

                    # Combine all losses with weighted sum
                    loss = L_pose + 0.1 * L_shape + 0.1 * L_joints
                    # Divide loss by 8 for gradient accumulation over 8 steps
                    loss = loss / 8  # grad accumulation

                # Scale loss and backward pass for mixed precision training
                scaler.scale(loss).backward()

                # Update weights every 8 steps (gradient accumulation)
                if (step + 1) % 8 == 0:
                    # Unscale gradients and take optimizer step
                    scaler.step(optimizer)
                    # Update scaler for next iteration
                    scaler.update()
                    # Reset gradients for next accumulation
                    optimizer.zero_grad()

                # Accumulate loss for epoch statistics
                total_loss += loss.item() * 8
                # Calculate standard deviation of pose predictions
                pose_std = pose_pred.std().item()

                # Update progress bar with current epoch and loss info
                progress.set_description(
                    # Format string with epoch, loss, and pose standard deviation
                    f"Epoch {epoch} | Loss {loss.item()*8:.4f} | std {pose_std:.3f}"
                )

            # ===== COLLAPSE DETECTION =====
            # Check if model predictions have collapsed to near-zero values
            if pose_std < 0.02 and epoch > 2:
                # Print warning message
                print("❌ Collapse detected. Stopping.")
                # Exit epoch loop if collapse detected
                break

            # ========== VALIDATION PHASE ==========
            # Set model to evaluation mode (disables dropout, batch norm)
            model.eval()
            # Initialize list to store validation PA-MPJPE scores
            pa_scores = []

            # Disable gradient computation during validation
            with torch.no_grad():
                # Iterate through validation batches
                for img, pose_gt, shape_gt in val_loader:

                    # Move image to device
                    img = img.to(device)
                    # Move ground truth pose to device
                    pose_gt = pose_gt.to(device)
                    # Move ground truth shape to device
                    shape_gt = shape_gt.to(device)

                    # Forward pass to get predictions (no gradients)
                    pred = model(img)
                    # Extract predicted pose parameters
                    pose_pred = pred[:, :48]
                    # Extract predicted shape parameters
                    shape_pred = pred[:, 48:58]

                    # Forward MANO with predicted parameters
                    out_pred = mano(
                        # Predicted global orientation
                        global_orient=pose_pred[:, :3].float(),
                        # Predicted hand pose
                        hand_pose=pose_pred[:, 3:].float(),
                        # Predicted shape
                        betas=shape_pred.float()
                    )

                    # Forward MANO with ground truth parameters
                    out_gt = mano(
                        # Ground truth global orientation
                        global_orient=pose_gt[:, :3].float(),
                        # Ground truth hand pose
                        hand_pose=pose_gt[:, 3:].float(),
                        # Ground truth shape
                        betas=shape_gt.float()
                    )

                    # Compute Procrustes aligned MPJPE metric
                    pa = compute_pa_mpjpe(
                        # Predicted joint positions
                        out_pred.joints,
                        # Ground truth joint positions
                        out_gt.joints
                    )

                    # Add score to list
                    pa_scores.append(pa)

            # Calculate mean PA-MPJPE across all validation samples
            mean_pa = np.mean(pa_scores)
            # Print validation results for this epoch
            print(f"[Epoch {epoch}] PA-MPJPE: {mean_pa:.4f}")

            # ===== SAVE CHECKPOINT =====
            # Save model, optimizer, and epoch information
            torch.save({
                # Current epoch number
                "epoch": epoch,
                # Model weights dictionary
                "model": model.state_dict(),
                # Optimizer state dictionary
                "optimizer": optimizer.state_dict()
                # Save to file with epoch number
            }, os.path.join(checkpoint_dir, f"epoch_{epoch}.pth"))

    # Handle keyboard interrupt (Ctrl+C) gracefully
    except KeyboardInterrupt:
        # Print interruption message
        print("\n⛔ Training interrupted by user.")
        # Inform user of checkpoint saving
        print("Saving checkpoint...")

        # Save interrupted checkpoint for later resumption
        torch.save({
            # Current epoch when interrupted
            "epoch": epoch,
            # Current model state
            "model": model.state_dict(),
            # Current optimizer state
            "optimizer": optimizer.state_dict()
            # Save with special name indicating interruption
        }, os.path.join(checkpoint_dir, f"interrupted_epoch_{epoch}.pth"))

        # Confirm checkpoint was saved
        print("Checkpoint saved. You can resume later.")

    # Print completion message
    print("Training finished.")


# ========================================
# COMMAND-LINE INTERFACE
# ========================================
# Run this code only when script is executed directly (not imported)
if __name__ == "__main__":

    # Create argument parser for command-line arguments
    parser = argparse.ArgumentParser()

    # Argument for dataset root directory path
    parser.add_argument(
        # Name of argument when called from command line
        "--data_root",
        # Data type is string
        type=str,
        # Default path if not specified
        default="data/FreiHAND/training"
    )

    # Argument for number of training epochs
    parser.add_argument(
        # Name of argument when called from command line
        "--epochs",
        # Data type is integer
        type=int,
        # Default number of epochs
        default=15
    )

    # Argument for maximum number of samples to load
    parser.add_argument(
        # Name of argument when called from command line
        "--max_samples",
        # Data type is integer
        type=int,
        # Default maximum samples (5000)
        default=5000
    )

    # Parse all command-line arguments
    args = parser.parse_args()

    # Call training function with parsed arguments
    train(args)
