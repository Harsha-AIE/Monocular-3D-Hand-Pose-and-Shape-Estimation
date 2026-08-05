# evaluate.py  — Projects 3 / 4 / 5
#
# Computes ALL standard hand-pose evaluation metrics on FreiHAND val split:
#
#   1. PA-MPJPE   — Procrustes-aligned joint error       (mm)
#   2. MPJPE      — Raw joint error (no alignment)       (mm)
#   3. PCK@T      — % joints within threshold T mm       (%, default T=20)
#   4. AUC        — Area under PCK curve  0→50 mm        (0–1)
#   5. Vertex Err — Mean mesh vertex error (if GT verts) (mm)
#   6. FPS        — Inference throughput                 (frames/s)
#
# Usage:
#   # Project 4 / 5  (HSE-GCN model in model.py)
#   python evaluate.py --checkpoint checkpoints/best_model.pth
#
#   # Project 3  (baseline ViT model — pass --project 3)
#   python evaluate.py --checkpoint checkpoints_baseline/best_model.pth --project 3
#
#   # Custom thresholds / sample count
#   python evaluate.py --checkpoint checkpoints/best_model.pth \
#                      --max_samples 1000 --pck_thresh 15 20 30
#
# Output:  console table  +  results_<project>.json

import os
import json
import time
import argparse
import importlib

import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader, random_split

from dataset    import FreiHANDDataset
from mano_layer import load_mano


# =============================================================================
# Metric functions
# =============================================================================

def procrustes_align(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    Align X to Y via Procrustes (remove rotation, translation, scale).
    Returns X aligned to Y.  Both (J, 3).
    """
    X0  = X - X.mean(0)
    Y0  = Y - Y.mean(0)
    U, s, Vt = np.linalg.svd(X0.T @ Y0)
    R   = U @ Vt
    # Handle reflection
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = U @ Vt
    scale = s.sum() / (X0 ** 2).sum()
    return scale * (X0 @ R) + Y.mean(0)


def compute_mpjpe(pred_joints: np.ndarray,
                  gt_joints:   np.ndarray) -> np.ndarray:
    """
    Raw MPJPE per joint.
    pred/gt: (B, J, 3)
    Returns: (B,) array of per-sample MPJPE in same units as input.
    """
    return np.sqrt(((pred_joints - gt_joints) ** 2).sum(-1)).mean(-1)


def compute_pa_mpjpe(pred_joints: np.ndarray,
                     gt_joints:   np.ndarray) -> np.ndarray:
    """
    PA-MPJPE per sample.
    pred/gt: (B, J, 3)
    Returns: (B,) array.
    """
    errors = []
    for b in range(pred_joints.shape[0]):
        X_al = procrustes_align(pred_joints[b], gt_joints[b])
        errors.append(np.sqrt(((X_al - gt_joints[b]) ** 2).sum(-1)).mean())
    return np.array(errors)


def compute_pck(pred_joints: np.ndarray,
                gt_joints:   np.ndarray,
                threshold_mm: float = 20.0) -> float:
    """
    PCK@threshold  (0–100 %).
    pred/gt: (B, J, 3)  — units must be mm.
    """
    dist = np.sqrt(((pred_joints - gt_joints) ** 2).sum(-1))   # (B, J)
    return float((dist < threshold_mm).mean() * 100.0)


def compute_auc(pred_joints: np.ndarray,
                gt_joints:   np.ndarray,
                min_thresh: float =  0.0,
                max_thresh: float = 50.0,
                steps:      int   = 100) -> float:
    """
    AUC of PCK curve from min_thresh to max_thresh mm.
    Returns value in [0, 1].
    """
    thresholds = np.linspace(min_thresh, max_thresh, steps)
    dist = np.sqrt(((pred_joints - gt_joints) ** 2).sum(-1))   # (B, J)
    pck_vals = [(dist < t).mean() for t in thresholds]
    # Trapezoidal integration, normalised to [0,1]
    auc = float(np.trapz(pck_vals, thresholds) / (max_thresh - min_thresh))
    return auc


def compute_vertex_error(pred_verts: np.ndarray,
                         gt_verts:   np.ndarray) -> np.ndarray:
    """
    Mean per-vertex error.
    pred/gt: (B, V, 3)  — units mm.
    Returns: (B,) array.
    """
    return np.sqrt(((pred_verts - gt_verts) ** 2).sum(-1)).mean(-1)


# =============================================================================
# Model loader  — supports both Project 3 baseline and Project 4/5 HSE model
# =============================================================================

def load_model(args, device):
    """
    Project 3: simple ViT→single-query regressor  (old hamer_model.py baseline)
    Project 4/5: HandModel from model.py (multi-scale GCN)
    """
    if args.project == 3:
        # Project 3 — try to import old baseline
        try:
            from hamer_model import build_model
            model = build_model(
                arch="baseline",
                num_template_tokens=1,
                num_decoder_layers=2,
            ).to(device)
            print("Loaded: Project 3 baseline (hamer_model.build_model)")
        except ImportError:
            print("[WARN] hamer_model.py not found — falling back to model.py HandModel")
            from model import HandModel
            model = HandModel(K=args.K, N=args.N).to(device)
    else:
        # Project 4 / 5
        from model import HandModel
        model = HandModel(K=args.K, N=args.N).to(device)
        print(f"Loaded: Project {args.project} HandModel (K={args.K}, N={args.N})")

    ckpt  = torch.load(args.checkpoint, map_location=device)
    state = ckpt.get("model", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  [WARN] {len(missing)} missing keys")
    if unexpected:
        print(f"  [WARN] {len(unexpected)} unexpected keys")

    model.eval()
    params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Parameters : {params:.1f} M")
    return model


# =============================================================================
# Scale helper — MANO outputs in metres, metrics expect mm
# =============================================================================

MANO_TO_MM = 1000.0   # multiply vertices/joints by this


# =============================================================================
# Main evaluation loop
# =============================================================================

def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  Project {args.project} Evaluation")
    print(f"  Checkpoint : {args.checkpoint}")
    print(f"  Device     : {device}")
    print(f"  Samples    : {args.max_samples}")
    print(f"{'='*60}\n")

    # ── Dataset ──────────────────────────────────────────────────────────────
    full_ds = FreiHANDDataset(args.data_root, max_samples=args.max_samples)
    val_n   = max(1, int(0.1 * len(full_ds)))
    train_n = len(full_ds) - val_n
    _, val_ds = random_split(
        full_ds, [train_n, val_n],
        generator=torch.Generator().manual_seed(42)   # reproducible split
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)
    print(f"Val samples : {len(val_ds)}")

    # ── Model + MANO ─────────────────────────────────────────────────────────
    model = load_model(args, device)
    mano  = load_mano(device=device, mano_model_path=args.mano_path)

    # ── Accumulators ─────────────────────────────────────────────────────────
    all_mpjpe       = []
    all_pa_mpjpe    = []
    all_vertex_err  = []
    all_joints_pred = []   # (N, J, 3) in mm — collected for PCK/AUC
    all_joints_gt   = []
    t_infer_list    = []

    # ── Inference loop ────────────────────────────────────────────────────────
    print("\nRunning inference ...")
    with torch.no_grad():
        for img, pose_gt, shape_gt in tqdm(val_loader, ncols=90, unit="sample"):

            img      = img.to(device)
            pose_gt  = pose_gt.to(device)
            shape_gt = shape_gt.to(device)

            # ── Model forward + timing ───────────────────────────────────────
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred = model(img)                       # (1, 61)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t_infer_list.append((time.perf_counter() - t0) * 1000)

            pose_pred  = pred[:, :48]
            shape_pred = pred[:, 48:58]

            # ── MANO forward for both pred and GT ────────────────────────────
            out_pred = mano(
                global_orient = pose_pred[:, :3].float(),
                hand_pose     = pose_pred[:, 3:].float(),
                betas         = shape_pred.float(),
            )
            out_gt = mano(
                global_orient = pose_gt[:, :3].float(),
                hand_pose     = pose_gt[:, 3:].float(),
                betas         = shape_gt.float(),
            )

            # Convert to numpy, metres → mm
            j_pred = out_pred.joints[0].cpu().numpy()    * MANO_TO_MM  # (J, 3)
            j_gt   = out_gt.joints[0].cpu().numpy()      * MANO_TO_MM
            v_pred = out_pred.vertices[0].cpu().numpy()  * MANO_TO_MM  # (778, 3)
            v_gt   = out_gt.vertices[0].cpu().numpy()    * MANO_TO_MM

            # ── Per-sample metrics ───────────────────────────────────────────
            mpjpe    = float(np.sqrt(((j_pred - j_gt) ** 2).sum(-1)).mean())
            pa_err   = float(compute_pa_mpjpe(
                j_pred[None], j_gt[None])[0])
            vert_err = float(np.sqrt(((v_pred - v_gt) ** 2).sum(-1)).mean())

            all_mpjpe.append(mpjpe)
            all_pa_mpjpe.append(pa_err)
            all_vertex_err.append(vert_err)
            all_joints_pred.append(j_pred)
            all_joints_gt.append(j_gt)

    # ── Aggregate ─────────────────────────────────────────────────────────────
    joints_pred_arr = np.stack(all_joints_pred)   # (N, J, 3)
    joints_gt_arr   = np.stack(all_joints_gt)

    mean_mpjpe    = float(np.mean(all_mpjpe))
    mean_pa_mpjpe = float(np.mean(all_pa_mpjpe))
    mean_vert_err = float(np.mean(all_vertex_err))

    # PCK at each requested threshold
    pck_results = {}
    for t in args.pck_thresh:
        pck_results[f"PCK@{t}mm"] = compute_pck(
            joints_pred_arr, joints_gt_arr, threshold_mm=float(t)
        )

    auc = compute_auc(joints_pred_arr, joints_gt_arr,
                      min_thresh=0.0, max_thresh=50.0, steps=100)

    # FPS
    mean_infer_ms = float(np.mean(t_infer_list))
    fps           = 1000.0 / (mean_infer_ms + 1e-6)

    # ── Print results ─────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  RESULTS — Project {args.project}")
    print(f"{'='*60}")
    print(f"  MPJPE          : {mean_mpjpe:7.2f} mm   (lower is better)")
    print(f"  PA-MPJPE       : {mean_pa_mpjpe:7.2f} mm   (lower is better)")
    for name, val in pck_results.items():
        print(f"  {name:<15s}: {val:6.2f} %   (higher is better)")
    print(f"  AUC (0–50mm)   : {auc:7.4f}      (higher is better)")
    print(f"  Vertex Error   : {mean_vert_err:7.2f} mm   (lower is better)")
    print(f"  Infer time     : {mean_infer_ms:7.1f} ms/frame")
    print(f"  FPS            : {fps:7.1f} fps")
    print(f"{'='*60}\n")

    # ── Percentile breakdown (useful for viva) ────────────────────────────────
    p50  = float(np.percentile(all_pa_mpjpe, 50))
    p90  = float(np.percentile(all_pa_mpjpe, 90))
    p95  = float(np.percentile(all_pa_mpjpe, 95))
    print(f"  PA-MPJPE percentiles:")
    print(f"    Median (p50) : {p50:.2f} mm")
    print(f"    p90          : {p90:.2f} mm")
    print(f"    p95          : {p95:.2f} mm")
    print()

    # ── Per-joint breakdown ───────────────────────────────────────────────────
    per_joint_err = np.sqrt(
        ((joints_pred_arr - joints_gt_arr) ** 2).sum(-1)
    ).mean(0)   # (J,)

    joint_names = [
        "Wrist",
        "Thumb_MCP", "Thumb_PIP", "Thumb_TIP",
        "Index_MCP", "Index_PIP", "Index_TIP",
        "Middle_MCP","Middle_PIP","Middle_TIP",
        "Ring_MCP",  "Ring_PIP",  "Ring_TIP",
        "Pinky_MCP", "Pinky_PIP", "Pinky_TIP",
    ]
    # Pad/trim to actual number of MANO joints (can be 21)
    n_joints = per_joint_err.shape[0]
    names    = joint_names[:n_joints] + \
               [f"Joint_{i}" for i in range(len(joint_names), n_joints)]

    print(f"  Per-joint MPJPE (mm):")
    for name, err in zip(names, per_joint_err):
        bar = "█" * int(err / 2)
        print(f"    {name:<14s}: {err:5.2f} mm  {bar}")
    print()

    # ── Save JSON ─────────────────────────────────────────────────────────────
    results = {
        "project":        args.project,
        "checkpoint":     args.checkpoint,
        "n_samples":      len(val_ds),
        "MPJPE_mm":       round(mean_mpjpe,    4),
        "PA_MPJPE_mm":    round(mean_pa_mpjpe, 4),
        "AUC_0_50mm":     round(auc,           4),
        "Vertex_Err_mm":  round(mean_vert_err, 4),
        "FPS":            round(fps,           2),
        "Infer_ms":       round(mean_infer_ms, 2),
        "PA_MPJPE_p50":   round(p50,           4),
        "PA_MPJPE_p90":   round(p90,           4),
        "PA_MPJPE_p95":   round(p95,           4),
        **{k: round(v, 2) for k, v in pck_results.items()},
        "per_joint_MPJPE_mm": {
            n: round(float(e), 4)
            for n, e in zip(names, per_joint_err)
        },
    }

    out_path = f"results_project{args.project}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved → {out_path}")

    return results


# =============================================================================
# Comparison helper — run after evaluating multiple projects
# =============================================================================

def compare_projects(json_paths: list):
    """Load multiple results JSON files and print a comparison table."""
    records = []
    for p in json_paths:
        if os.path.exists(p):
            with open(p) as f:
                records.append(json.load(f))

    if not records:
        print("No result files found to compare.")
        return

    cols = ["project", "PA_MPJPE_mm", "MPJPE_mm",
            "PCK@20mm", "AUC_0_50mm", "Vertex_Err_mm", "FPS"]

    # Header
    header = f"{'Project':>10} | {'PA-MPJPE':>10} | {'MPJPE':>8} | " \
             f"{'PCK@20mm':>10} | {'AUC':>8} | {'VertErr':>9} | {'FPS':>7}"
    print(f"\n{'='*len(header)}")
    print("  PROJECT COMPARISON")
    print(f"{'='*len(header)}")
    print(header)
    print("-" * len(header))
    for r in records:
        pck = r.get("PCK@20mm", r.get("PCK@20.0mm", "N/A"))
        pck_s = f"{pck:8.2f}%" if isinstance(pck, float) else f"{'N/A':>9}"
        print(f"  {'P'+str(r['project']):>8} | "
              f"{r.get('PA_MPJPE_mm', 0):>9.2f} | "
              f"{r.get('MPJPE_mm', 0):>8.2f} | "
              f"{pck_s} | "
              f"{r.get('AUC_0_50mm', 0):>8.4f} | "
              f"{r.get('Vertex_Err_mm', 0):>9.2f} | "
              f"{r.get('FPS', 0):>7.1f}")
    print(f"{'='*len(header)}\n")


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Evaluate hand pose metrics for Projects 3 / 4 / 5",
    )

    # Which project
    parser.add_argument("--project", type=int, default=5,
                        choices=[3, 4, 5],
                        help="Project number: 3=baseline, 4=GCN-METRO, 5=HSE-GCN")

    # Paths
    parser.add_argument("--checkpoint",  type=str,
                        default="checkpoints/best_model.pth")
    parser.add_argument("--data_root",   type=str,
                        default="data/FreiHAND/training")
    parser.add_argument("--mano_path",   type=str,
                        default="data/MANO/mano_v1_2/models")

    # Model dims (must match training)
    parser.add_argument("--K", type=int, default=16,
                        help="Template tokens (Project 4/5 only)")
    parser.add_argument("--N", type=int, default=4,
                        help="Decoder layers  (Project 4/5 only)")

    # Eval settings
    parser.add_argument("--max_samples", type=int, default=5000,
                        help="Max dataset samples (uses 10%% as val split)")
    parser.add_argument("--pck_thresh",  type=float, nargs="+",
                        default=[10.0, 15.0, 20.0, 30.0],
                        help="PCK thresholds in mm (space-separated)")

    # Compare mode
    parser.add_argument("--compare", action="store_true", default=False,
                        help="After eval, compare all results_projectN.json files found")

    args = parser.parse_args()
    evaluate(args)

    if args.compare:
        compare_projects([
            "results_project3.json",
            "results_project4.json",
            "results_project5.json",
        ])
# How to use it
# Evaluate each project separately:
# bash# Project 3 (old baseline checkpoint)
# python evaluate.py --project 3 --checkpoint hamer_epoch\epoch_5.pth

# # Project 4 (single-scale GCN)
# python evaluate.py --project 4 --checkpoint checkpoints_p4/best_model.pth

# # Project 5 (HSE multi-scale GCN — current model.py)
# python evaluate.py --project 5 --checkpoint checkpoints/best_model.pth
# Compare all three at once (run after all three evals):
# bashpython evaluate.py --project 5 --checkpoint checkpoints/best_model.pth --compare
