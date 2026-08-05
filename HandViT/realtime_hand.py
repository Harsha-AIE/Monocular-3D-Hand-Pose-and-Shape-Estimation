# Import OpenCV for video and image processing
import cv2
# Import PyTorch for neural network inference
import torch
# Import Open3D for 3D visualization and mesh handling
import open3d as o3d
# Import NumPy for numerical computations
import numpy as np
# Import deque for efficient temporal buffering
from collections import deque

# Import custom MANO parameter regressor model
from hamer_model import MANORegressor
# Import MANO hand model loading function
from mano_layer import load_mano
# Import image normalization utility
from utils import normalize_image

# ========================================
# COMPUTE DEVICE SELECTION
# ========================================
# Detect and select GPU if available, otherwise use CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Print selected device for verification
print("Using device:", device)

# ========================================
# MODEL LOADING
# ========================================
# Create MANO parameter regressor and move to device
model = MANORegressor().to(device)

# Load pre-trained model checkpoint from file
ckpt = torch.load("hamer_epoch/epoch_5.pth", map_location=device)

# Extract model weights from checkpoint (handle different save formats)
# Check if checkpoint uses 'model' key
if "model" in ckpt:
    # Use nested 'model' state dict from checkpoint
    state_dict = ckpt["model"]
# Otherwise use checkpoint directly as state dict
else:
    # Use checkpoint as state dict directly
    state_dict = ckpt

# Load weights into model, allowing some keys to be missing
missing, unexpected = model.load_state_dict(state_dict, strict=False)

# Print any missing keys from the checkpoint
print("Missing keys:", missing)
# Print any unexpected keys in the checkpoint
print("Unexpected keys:", unexpected)

# Set model to evaluation mode (disables dropout, batch norm)
model.eval()
# Confirm model loaded successfully
print("Model loaded")

# ========================================
# LOAD MANO HAND MODEL
# ========================================
# Load MANO hand model for 3D mesh generation
mano = load_mano(
    # Device to run MANO on
    device=device,
    # Path to MANO model files
    mano_model_path="data/MANO/mano_v1_2/models"
)

# ========================================
# 3D TRANSFORMATION MATRIX
# ========================================
# Define rotation matrix to fix hand orientation from image space to 3D space
ROT_FIX = np.array([
    # Flip X-axis
    [-1,  0,  0],
    # Keep Y-axis unchanged
    [ 0,  1,  0],
    # Flip Z-axis
    [ 0,  0, -1]
])

# ========================================
# OPEN3D 3D VISUALIZATION SETUP
# ========================================
# Create an empty 3D mesh for hand visualization
mesh = o3d.geometry.TriangleMesh()
# Initialize vertices with zeros (will be updated each frame)
mesh.vertices = o3d.utility.Vector3dVector(
    # Create 778 zero vectors (standard MANO vertex count)
    np.zeros((778, 3))
)
# Set mesh triangles from MANO face definitions
mesh.triangles = o3d.utility.Vector3iVector(mano.faces)
# Compute vertex normals for proper lighting and rendering
mesh.compute_vertex_normals()

# Create Open3D visualizer with callback support
vis = o3d.visualization.VisualizerWithKeyCallback()
# Create visualization window with specified title and resolution
vis.create_window("HaMeR 3D Hand", width=600, height=600)
# Add initial mesh geometry to visualizer
vis.add_geometry(mesh)

# Flag to track if camera has been initialized
camera_initialized = False

# ========================================
# WEBCAM INITIALIZATION
# ========================================
# Open default webcam (0 is typically the default camera)
cap = cv2.VideoCapture(0)
# Print whether webcam was successfully opened
print("Webcam opened:", cap.isOpened())
# Print instruction to user
print("Press 'q' to quit")

# ========================================
# TEMPORAL SMOOTHING BUFFER
# ========================================
# Set buffer size for temporal smoothing (average last 5 predictions)
BUFFER_SIZE = 5
# Create deque to store recent pose predictions for averaging
theta_buffer = deque(maxlen=BUFFER_SIZE)

# ========================================
# REALTIME HAND POSE ESTIMATION LOOP
# ========================================
# Infinite loop for continuous video processing
while True:

    # Read frame from webcam
    ret, frame = cap.read()
    # Check if frame was successfully captured
    if not ret:
        # Exit loop if frame capture fails
        break

    # Flip frame horizontally for mirror effect (webcam convention)
    frame = cv2.flip(frame, 1)

    # ========== PREPROCESS IMAGE ==========
    # Convert frame from BGR (OpenCV default) to RGB
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Resize image to 224x224 pixels (ViT input size)
    img = cv2.resize(img, (224, 224))
    # Normalize pixel values to [0, 1] range
    img = normalize_image(img)

    # ========== CONVERT TO TENSOR ==========
    # Convert image to PyTorch tensor and prepare for model input
    img_tensor = (
        # Convert numpy array to tensor
        torch.tensor(img)
        # Permute dimensions from HWC to CHW format
        .permute(2, 0, 1)
        # Convert to float32 data type
        .float()
        # Add batch dimension
        .unsqueeze(0)
        # Move to computation device
        .to(device)
    )

    # ========== MODEL INFERENCE ==========
    # Run model inference without computing gradients
    with torch.no_grad():
        # Use automatic mixed precision for faster inference
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            # Forward pass to get MANO parameters (61D: 48 pose + 10 shape + 3 trans)
            theta = model(img_tensor)

    # ========== TEMPORAL SMOOTHING ==========
    # Add current prediction to buffer
    theta_buffer.append(theta)

    # Wait for buffer to fill before processing (avoid initial jumpy results)
    if len(theta_buffer) < BUFFER_SIZE:
        # Display current frame
        cv2.imshow("Webcam", frame)
        # Check for 'q' key press to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            # Exit main loop
            break
        # Continue to next iteration without rendering 3D mesh
        continue

    # ========== AVERAGE POSE PREDICTIONS ==========
    # Stack all buffered predictions into a tensor
    theta_avg = torch.stack(list(theta_buffer), dim=0).mean(dim=0)

    # ========== EXTRACT MANO PARAMETERS ==========
    # Extract pose parameters (first 48 dimensions: 3 global orient + 45 hand pose)
    pose = theta_avg[:, :48]
    # Extract hand shape parameters (dimensions 48-57: 10 shape coefficients)
    betas = theta_avg[:, 48:58]

    # ========== FORWARD MANO ==========
    # Run MANO to convert pose/shape to 3D vertices
    out = mano(
        # Global hand rotation in axis-angle format
        global_orient=pose[:, :3].float(),
        # Hand pose PCA coefficients
        hand_pose=pose[:, 3:].float(),
        # Hand shape PCA coefficients
        betas=betas.float()
    )

    # ========== APPLY ORIENTATION FIX ==========
    # Extract vertices from MANO output (first sample in batch)
    verts = out.vertices[0].detach().cpu().numpy()
    # Apply rotation matrix to fix coordinate system orientation
    verts = verts @ ROT_FIX.T

    # ========== UPDATE 3D MESH ==========
    # Update mesh vertices with new hand vertices
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    # Recompute vertex normals for updated mesh
    mesh.compute_vertex_normals()

    # ========== INITIALIZE CAMERA VIEW ==========
    # On first frame with valid data, set up camera to view the hand
    if not camera_initialized:
        # Reset view to fit all geometry in frame
        vis.reset_view_point(True)
        # Mark camera as initialized
        camera_initialized = True

    # ========== RENDER 3D VISUALIZATION ==========
    # Update mesh geometry in visualization
    vis.update_geometry(mesh)
    # Process pending visualization events (window interactions)
    vis.poll_events()
    # Update visualization renderer with new frame
    vis.update_renderer()

    # ========== DISPLAY WEBCAM FRAME ==========
    # Show webcam frame with OpenCV
    cv2.imshow("Webcam", frame)
    # Check for 'q' key press to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        # Exit main loop
        break

# ========================================
# CLEANUP
# ========================================
# Release webcam resource
cap.release()
# Close all OpenCV windows
cv2.destroyAllWindows()
# Close Open3D visualization window
vis.destroy_window()
