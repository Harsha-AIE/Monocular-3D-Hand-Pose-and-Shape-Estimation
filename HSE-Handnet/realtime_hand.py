# realtime_hand.py  — Project 4  (HSE-GCN, Low-FPS Optimised)
#
# Bugs fixed vs previous version:
#   FIX 1 : mano loaded BEFORE mesh init (was used before being defined)
#   FIX 2 : ROT_FIX moved to top of run() — was scoped inside if-block, crashed on skip frames
#   FIX 3 : input tensor pipeline simplified — removed broken pre-alloc chain
#   FIX 4 : model.half() removed — BatchNorm layers fail silently in fp16
#           replaced with torch.amp.autocast only (correct approach)
#   FIX 5 : last_verts initialised to a T-pose hand (not zeros) so first frame is visible
#   FIX 6 : mano.faces cast to int32 explicitly for Open3D
#   FIX 7 : cam_init reset logic — reset_view_point called after first REAL mesh, not zeros
#   FIX 8 : mesh update only called when we have real vertices (has_real_verts flag)

import argparse
import time
import threading

import cv2
import torch
import numpy as np
import open3d as o3d
from collections import deque

from model      import HandModel
from mano_layer import load_mano


# =============================================================================
# One-Euro Filter  — adaptive low-pass smoothing (Casiez et al., CHI 2012)
# =============================================================================

class OneEuroFilter:
    def __init__(self, freq: float = 10.0, min_cutoff: float = 1.0,
                 beta: float = 0.05, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta       = beta
        self.d_cutoff   = d_cutoff
        self._x_prev    = None
        self._dx_prev   = None
        self._t_prev    = None

    @staticmethod
    def _alpha(cutoff, freq):
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau * freq)

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        if self._x_prev is None:
            self._x_prev  = x.copy()
            self._dx_prev = np.zeros_like(x)
            self._t_prev  = t
            return x.copy()

        dt   = max(t - self._t_prev, 1e-6)
        freq = 1.0 / dt

        dx     = (x - self._x_prev) * freq
        a_d    = self._alpha(self.d_cutoff, freq)
        dx_f   = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_f)
        a      = self._alpha(cutoff, freq)
        x_f    = a * x + (1.0 - a) * self._x_prev

        self._x_prev  = x_f
        self._dx_prev = dx_f
        self._t_prev  = t
        return x_f.astype(x.dtype)


# =============================================================================
# Vertex colouring — blue (wrist) → red (fingertips)
# =============================================================================

def _colour_verts(verts: np.ndarray) -> np.ndarray:
    y = verts[:, 1]
    rng = y.max() - y.min()
    t   = (y - y.min()) / (rng + 1e-6)
    colours       = np.zeros((len(verts), 3), dtype=np.float64)
    colours[:, 0] = t.astype(np.float64)        # R → fingertips
    colours[:, 1] = 0.35
    colours[:, 2] = (1.0 - t).astype(np.float64)  # B → wrist
    return colours


# =============================================================================
# Preprocessing  — BGR frame → (3, 224, 224) float32 tensor, ImageNet-normalised
# =============================================================================

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def preprocess(frame: np.ndarray) -> torch.Tensor:
    """BGR frame → (1, 3, 224, 224) float32 CPU tensor."""
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0
    img = (img - _MEAN) / _STD                    # ImageNet normalisation
    img = img.transpose(2, 0, 1)                  # HWC → CHW
    return torch.from_numpy(img).unsqueeze(0)      # (1, 3, 224, 224)


# =============================================================================
# Async frame grabber — always delivers the LATEST camera frame
# =============================================================================

class FrameGrabber(threading.Thread):
    """Background thread that continuously reads from the camera.
    Prevents buffer back-log when inference is slower than camera FPS."""

    def __init__(self, src: int = 0):
        super().__init__(daemon=True)
        self.cap   = cv2.VideoCapture(src)
        self.frame = None
        self.lock  = threading.Lock()
        self._stop = threading.Event()
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera index {src}. "
                               f"Try --cam 1 if you have multiple cameras.")

    def run(self):
        while not self._stop.is_set():
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.frame = frame
            else:
                time.sleep(0.005)

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self._stop.set()
        self.cap.release()


# =============================================================================
# Main
# =============================================================================

def run(args):
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp  = (device.type == "cuda")   # autocast only on CUDA

    print(f"Device      : {device}")
    print(f"AMP (fp16)  : {use_amp}")
    print(f"Infer every : {args.infer_every} frames")

    # ── FIX 1: Load MANO FIRST — needed for mano.faces in mesh init ──────────
    print("Loading MANO ...")
    mano = load_mano(device=device, mano_model_path=args.mano_path)
    faces_np = np.array(mano.faces, dtype=np.int32)   # FIX 6: explicit int32

    # ── Load model ───────────────────────────────────────────────────────────
    print("Loading model ...")
    model = HandModel(K=args.K, N=args.N).to(device)

    ckpt  = torch.load(args.checkpoint, map_location=device)
    state = ckpt.get("model", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[WARN] {len(missing)} missing keys (normal if resuming partial ckpt)")
    if unexpected:
        print(f"[WARN] {len(unexpected)} unexpected keys")

    model.eval()
    # FIX 4: do NOT call model.half() — BatchNorm breaks silently in fp16
    # Use torch.amp.autocast instead (handles BN correctly in fp32)

    if args.compile and hasattr(torch, "compile"):
        print("Compiling model (first forward will be slow) ...")
        model = torch.compile(model, mode="reduce-overhead")

    params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model ready : {params:.1f} M params")

    # ── FIX 2: ROT_FIX defined here — available on ALL frames ────────────────
    ROT_FIX = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.float32)

    # ── One-Euro Filter (61D theta) ──────────────────────────────────────────
    oef = OneEuroFilter(
        freq        = max(1.0, 30.0 / args.infer_every),
        min_cutoff  = args.oef_min_cutoff,
        beta        = args.oef_beta,
    )

    # ── FIX 5: Generate a neutral T-pose hand for initial visible mesh ────────
    print("Generating neutral hand mesh ...")
    with torch.no_grad():
        neutral_out = mano(
            global_orient = torch.zeros(1, 3,  device=device),
            hand_pose     = torch.zeros(1, 45, device=device),
            betas         = torch.zeros(1, 10, device=device),
        )
    last_verts    = neutral_out.vertices[0].cpu().numpy() @ ROT_FIX.T
    has_real_verts = False   # FIX 7: track whether we have inference-based verts

    # ── Open3D window ────────────────────────────────────────────────────────
    mesh_o3d = o3d.geometry.TriangleMesh()
    mesh_o3d.vertices    = o3d.utility.Vector3dVector(last_verts.astype(np.float64))
    mesh_o3d.triangles   = o3d.utility.Vector3iVector(faces_np)
    mesh_o3d.vertex_colors = o3d.utility.Vector3dVector(_colour_verts(last_verts))
    mesh_o3d.compute_vertex_normals()

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window("Project 4 — 3D Hand (HSE-GCN)", width=640, height=640)
    vis.add_geometry(mesh_o3d)

    opt = vis.get_render_option()
    opt.background_color    = np.array([0.08, 0.08, 0.12])
    opt.mesh_show_back_face = True
    opt.light_on            = True

    # Set a good initial camera viewpoint
    ctr = vis.get_view_control()
    ctr.set_zoom(0.8)

    cam_reset_done = False

    # ── Async camera ─────────────────────────────────────────────────────────
    grabber = FrameGrabber(src=args.cam)
    grabber.start()
    print("Camera started. Press  q  to quit.")

    # ── Timing / FPS state ───────────────────────────────────────────────────
    frame_count     = 0
    t_infer_ms_buf  = deque(maxlen=30)
    t_display_buf   = deque(maxlen=30)
    t_prev          = time.perf_counter()

    try:
        while True:
            frame = grabber.read()
            if frame is None:
                time.sleep(0.005)
                continue

            frame = cv2.flip(frame, 1)
            frame_count += 1

            t_now = time.perf_counter()
            t_display_buf.append(t_now - t_prev)
            t_prev = t_now
            display_fps = 1.0 / (np.mean(t_display_buf) + 1e-6)

            run_inference = (frame_count % args.infer_every == 0)

            # ── Inference ────────────────────────────────────────────────────
            if run_inference:
                t0 = time.perf_counter()

                # FIX 3: simple, reliable tensor construction
                inp = preprocess(frame).to(device)   # (1,3,224,224) float32

                with torch.no_grad():
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        theta = model(inp)             # (1, 61) float32

                theta_np = theta[0].float().cpu().numpy()   # (61,) float32

                # One-Euro Filter smoothing
                theta_np = oef(theta_np, t_now)

                # MANO forward → vertices
                theta_t = torch.from_numpy(theta_np).unsqueeze(0).to(device)
                with torch.no_grad():
                    mano_out = mano(
                        global_orient = theta_t[:, :3].float(),
                        hand_pose     = theta_t[:, 3:48].float(),
                        betas         = theta_t[:, 48:58].float(),
                    )

                last_verts      = mano_out.vertices[0].detach().cpu().numpy() @ ROT_FIX.T
                has_real_verts  = True

                t_infer_ms_buf.append((time.perf_counter() - t0) * 1000)

            # ── Update Open3D mesh ────────────────────────────────────────────
            # FIX 8: always update mesh (using last_verts, neutral or inferred)
            mesh_o3d.vertices     = o3d.utility.Vector3dVector(
                last_verts.astype(np.float64)
            )
            mesh_o3d.vertex_colors = o3d.utility.Vector3dVector(
                _colour_verts(last_verts)
            )
            mesh_o3d.compute_vertex_normals()
            vis.update_geometry(mesh_o3d)

            # FIX 7: reset camera only once, after first real inference result
            if has_real_verts and not cam_reset_done:
                vis.reset_view_point(True)
                cam_reset_done = True

            vis.poll_events()
            vis.update_renderer()

            # ── Webcam overlay ────────────────────────────────────────────────
            avg_ms    = np.mean(t_infer_ms_buf) if t_infer_ms_buf else 0.0
            infer_fps = 1000.0 / (avg_ms + 1e-6)

            disp = frame.copy()
            # Status dot: green when inference ran this frame, grey otherwise
            dot_col = (0, 220, 80) if run_inference else (100, 100, 100)
            cv2.circle(disp, (disp.shape[1] - 22, 22), 9, dot_col, -1)

            cv2.putText(disp, f"Display : {display_fps:5.1f} FPS",
                        (10, 30),  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 120), 2)
            cv2.putText(disp, f"Model   : {infer_fps:5.1f} FPS  ({avg_ms:.0f} ms)",
                        (10, 58),  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 210, 255), 2)
            cv2.putText(disp,
                        f"Skip 1/{args.infer_every}  |  AMP:{use_amp}  |  "
                        f"{'LIVE' if has_real_verts else 'WARMUP'}",
                        (10, 86),  cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1)

            cv2.imshow("Webcam (q=quit)", disp)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

            if not run_inference:
                time.sleep(0.001)   # yield CPU on skipped frames

    except KeyboardInterrupt:
        print("\nCtrl-C received — exiting.")

    finally:
        grabber.stop()
        cv2.destroyAllWindows()
        vis.destroy_window()
        print("Cleanup done.")


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Real-time 3D hand mesh (Project 4 HSE-GCN model)",
    )

    # Model
    parser.add_argument("--checkpoint",  type=str, default="checkpoints/best_model.pth",
                        help="Path to saved checkpoint (.pth)")
    parser.add_argument("--mano_path",   type=str, default="data/MANO/mano_v1_2/models",
                        help="Path to MANO model folder (containing MANO_RIGHT.pkl)")
    parser.add_argument("--K", type=int, default=16,
                        help="Template tokens — MUST match training value")
    parser.add_argument("--N", type=int, default=4,
                        help="Decoder layers  — MUST match training value")

    # Camera
    parser.add_argument("--cam", type=int, default=0,
                        help="Camera index (try 1 if 0 is wrong camera)")

    # Low-FPS tuning
    parser.add_argument("--infer_every", type=int, default=3,
                        help="Run model every N frames.  "
                             "2=fast GPU, 3=default RTX3050, 5-6=CPU/weak GPU")

    # Precision / compilation
    parser.add_argument("--compile", action="store_true", default=False,
                        help="torch.compile() for ~20%% speedup (PyTorch 2.x only, "
                             "first forward is slow)")

    # One-Euro Filter
    parser.add_argument("--oef_min_cutoff", type=float, default=1.0,
                        help="Smoothing at rest — lower = smoother (try 0.5)")
    parser.add_argument("--oef_beta",       type=float, default=0.05,
                        help="Lag on fast motion — higher = less lag (try 0.1)")

    args = parser.parse_args()
    run(args)
