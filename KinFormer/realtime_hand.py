import cv2
import torch
import open3d as o3d
import numpy as np
from collections import deque

from hamer_model import build_model      # <- NEW: uses Project 4 builder
from mano_layer import load_mano
from utils import normalize_image


# --------------------------------------------------
# Device
# --------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# --------------------------------------------------
# Load Project 4 Model (METRO + topology)
# --------------------------------------------------
model = build_model(
    arch="metro_topology",
    num_template_tokens=16,    # must match training
    num_decoder_layers=4,      # must match training
).to(device)

ckpt = torch.load(
    "checkpoints_metro_topology/best_model.pth",
    map_location=device,
)

# Your training saved dict format (Lightning-style)
state_dict = ckpt.get("model", ckpt)

missing, unexpected = model.load_state_dict(state_dict, strict=False)
print("Missing keys:", missing)
print("Unexpected keys:", unexpected)

model.eval()
print("Model loaded")


# --------------------------------------------------
# Load MANO (same as before)
# --------------------------------------------------
mano = load_mano(
    device=device,
    mano_model_path="data/MANO/mano_v1_2/models"
)


# --------------------------------------------------
# Orientation Fix
# --------------------------------------------------
ROT_FIX = np.array([
    [-1,  0,  0],
    [ 0,  1,  0],
    [ 0,  0, -1]
])


# --------------------------------------------------
# Open3D Init
# --------------------------------------------------
mesh = o3d.geometry.TriangleMesh()
mesh.vertices = o3d.utility.Vector3dVector(
    np.zeros((778, 3))
)
mesh.triangles = o3d.utility.Vector3iVector(mano.faces)
mesh.compute_vertex_normals()

vis = o3d.visualization.VisualizerWithKeyCallback()
vis.create_window("Project 4 — 3D Hand", width=600, height=600)
vis.add_geometry(mesh)

camera_initialized = False


# --------------------------------------------------
# Webcam
# --------------------------------------------------
cap = cv2.VideoCapture(0)
print("Webcam opened:", cap.isOpened())
print("Press 'q' to quit")


# --------------------------------------------------
# Temporal Buffer
# --------------------------------------------------
BUFFER_SIZE = 5
theta_buffer = deque(maxlen=BUFFER_SIZE)


# --------------------------------------------------
# Main Loop
# --------------------------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    img = normalize_image(img)

    img_tensor = (
        torch.tensor(img)
        .permute(2, 0, 1)
        .float()
        .unsqueeze(0)
        .to(device)
    )

    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            theta = model(img_tensor)

    theta_buffer.append(theta)

    if len(theta_buffer) < BUFFER_SIZE:
        cv2.imshow("Webcam", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        continue

    theta_avg = torch.stack(list(theta_buffer), dim=0).mean(dim=0)

    pose  = theta_avg[:, :48]
    betas = theta_avg[:, 48:58]

    out = mano(
        global_orient=pose[:, :3].float(),
        hand_pose=pose[:, 3:].float(),
        betas=betas.float()
    )

    verts = out.vertices[0].detach().cpu().numpy()
    verts = verts @ ROT_FIX.T

    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.compute_vertex_normals()

    if not camera_initialized:
        vis.reset_view_point(True)
        camera_initialized = True

    vis.update_geometry(mesh)
    vis.poll_events()
    vis.update_renderer()

    cv2.imshow("Webcam", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# --------------------------------------------------
# Cleanup
# --------------------------------------------------
cap.release()
cv2.destroyAllWindows()
vis.destroy_window()
