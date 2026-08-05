# train.py  — Project 4
# Single architecture: METRO + Topology-Aware Kinematic Attention
#
# Features:
#   ✅ Wall-clock time budget  (--time_budget_hours, default 4.5)
#   ✅ Stop-loss on loss explosion  (--loss_explosion_factor, default 10)
#   ✅ Early stopping on val PA-MPJPE  (--patience, default 5)
#   ✅ Collapse guard  (pose_std < 0.02 after epoch 2)
#   ✅ Rich tqdm — outer epoch bar + inner step bar with live metrics
#   ✅ TXT + JSONL log files per run
#   ✅ Interrupt / resume  (Ctrl-C saves state; re-run to continue)
#   ✅ best_model.pth saved separately

import os
import glob
import time
import json
import logging
import argparse
import datetime

import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader, random_split
from torch.cuda.amp import GradScaler, autocast

from dataset    import FreiHANDDataset
from model      import HandModel
from mano_layer import load_mano


# =============================================================================
# Logging
# =============================================================================

def setup_logging(log_dir: str):
    os.makedirs(log_dir, exist_ok=True)
    ts     = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_fp = os.path.join(log_dir, f"train_{ts}.txt")

    logger = logging.getLogger("train")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fh = logging.FileHandler(log_fp)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(ch)

    logger.info(f"Log → {log_fp}")
    return logger, log_fp


def jlog(fp: str, record: dict):
    """Append one record to a JSON-lines file."""
    with open(fp, "a") as f:
        f.write(json.dumps(record) + "\n")


# =============================================================================
# PA-MPJPE
# =============================================================================

def compute_pa_mpjpe(pred, gt) -> float:
    errors = []
    for b in range(pred.shape[0]):
        X  = pred[b].cpu().numpy()
        Y  = gt[b].cpu().numpy()
        X0 = X - X.mean(0)
        Y0 = Y - Y.mean(0)
        U, _, Vt = np.linalg.svd(X0.T @ Y0)
        R        = U @ Vt
        errors.append(np.sqrt(((X0 @ R - Y0) ** 2).sum(axis=1)).mean())
    return float(np.mean(errors))


# =============================================================================
# Helpers
# =============================================================================

def hms(seconds: float) -> str:
    return str(datetime.timedelta(seconds=int(seconds)))


def save_ckpt(path, epoch, model, optimizer, scaler,
              pa, best_pa, elapsed, note=""):
    torch.save({
        "epoch":     epoch,
        "model":     model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler":    scaler.state_dict(),
        "pa_mpjpe":  pa,
        "best_pa":   best_pa,
        "elapsed":   elapsed,
        "note":      note,
    }, path)


# =============================================================================
# Train
# =============================================================================

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_dir = "checkpoints"
    log_dir  = "logs"
    os.makedirs(ckpt_dir, exist_ok=True)

    logger, log_txt = setup_logging(log_dir)
    json_fp         = log_txt.replace(".txt", ".jsonl")

    logger.info(f"Device          : {device}")
    logger.info(f"K (templates)   : {args.K}")
    logger.info(f"N (dec layers)  : {args.N}")
    logger.info(f"Time budget     : {args.time_budget_hours} h")
    logger.info(f"Loss explosion  : >{args.loss_explosion_factor}× best → stop")
    logger.info(f"Early stop      : patience={args.patience}")
    logger.info(str(vars(args)))

    # ── Dataset ──────────────────────────────────────────────────────────────
    full_ds  = FreiHANDDataset(args.data_root, max_samples=args.max_samples)
    val_n    = int(0.1 * len(full_ds))
    train_n  = len(full_ds) - val_n
    train_ds, val_ds = random_split(full_ds, [train_n, val_n])

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=1, shuffle=False,
                              num_workers=0)
    logger.info(f"Train={len(train_ds)}  Val={len(val_ds)}")

    # ── Model ────────────────────────────────────────────────────────────────
    model     = HandModel(K=args.K, N=args.N).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler    = GradScaler()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, verbose=False
    )
    mano = load_mano(device=device, mano_model_path=args.mano_path)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info(f"Model params    : {total_params:.1f} M")

    # ── Resume ───────────────────────────────────────────────────────────────
    start_epoch    = 0
    best_pa        = float("inf")
    best_loss      = float("inf")
    elapsed_before = 0.0
    no_improve     = 0

    ckpts = glob.glob(os.path.join(ckpt_dir, "*.pth"))
    if ckpts:
        latest = max(ckpts, key=os.path.getctime)
        logger.info(f"Resuming from   : {latest}")
        ck = torch.load(latest, map_location=device)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        start_epoch    = ck.get("epoch", 0) + 1
        best_pa        = ck.get("best_pa", float("inf"))
        elapsed_before = ck.get("elapsed", 0.0)
        logger.info(f"Resumed epoch={start_epoch}  "
                    f"best_PA={best_pa:.4f}  "
                    f"prev_time={hms(elapsed_before)}")

    # ── Time budget ──────────────────────────────────────────────────────────
    budget_s   = args.time_budget_hours * 3600
    wall_start = time.time()

    def elapsed():
        return elapsed_before + (time.time() - wall_start)

    def remaining():
        return budget_s - elapsed()

    # ── Outer epoch bar ──────────────────────────────────────────────────────
    epoch_bar = tqdm(
        range(start_epoch, args.epochs),
        desc="Training",
        unit="ep",
        ncols=120,
        colour="cyan",
    )

    stop_reason = ""
    epoch       = start_epoch

    try:
        for epoch in epoch_bar:

            # ── Time budget check ────────────────────────────────────────────
            if remaining() <= 0:
                stop_reason = "TIME_BUDGET"
                logger.info(f"Time budget exhausted ({hms(elapsed())}). Stopping.")
                break

            model.train()
            optimizer.zero_grad()
            total_loss = 0.0
            pose_std   = 0.0
            steps_done = 0

            # ── Inner step bar ───────────────────────────────────────────────
            step_bar = tqdm(
                train_loader,
                desc=f"Ep {epoch:03d}",
                unit="step",
                ncols=130,
                leave=False,
                colour="green",
            )

            for step, (img, pose_gt, shape_gt) in enumerate(step_bar):

                # Check budget every 50 steps
                if step % 50 == 0 and remaining() <= 60:
                    stop_reason = "TIME_BUDGET"
                    logger.warning("< 60 s left — breaking step loop.")
                    break

                img      = img.to(device)
                pose_gt  = pose_gt.to(device)
                shape_gt = shape_gt.to(device)

                with autocast():
                    pred       = model(img)
                    pose_pred  = pred[:, :48]
                    shape_pred = pred[:, 48:58]

                    L_pose  = ((pose_pred  - pose_gt ) ** 2).mean()
                    L_shape = ((shape_pred - shape_gt) ** 2).mean()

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
                    L_joints = torch.abs(out_pred.joints - out_gt.joints).mean()

                    # Regularisation:
                    #   topo_reg — keeps TopologyAwareBias M weights bounded
                    #   gcn_reg  — small L2 on NoffGConv W1/W2 weights to
                    #              prevent the GCN from dominating early training
                    # topo_reg : keeps TopologyAwareBias M weights bounded
                    # gcn_reg  : L2 on all 3 scale GCN weights (fine/mid/coarse)
                    #            prevents any one scale from dominating early on
                    topo_reg = sum(
                        layer.topo_bias.M.pow(2).mean()
                        for layer in model.decoder
                    )
                    gcn_reg = sum(
                        layer.gcn.gcn_fine.W1.weight.pow(2).mean()   +
                        layer.gcn.gcn_fine.W2.weight.pow(2).mean()   +
                        layer.gcn.gcn_mid.W1.weight.pow(2).mean()    +
                        layer.gcn.gcn_mid.W2.weight.pow(2).mean()    +
                        layer.gcn.gcn_coarse.W1.weight.pow(2).mean() +
                        layer.gcn.gcn_coarse.W2.weight.pow(2).mean()
                        for layer in model.decoder
                    )
                    loss = (L_pose + 0.1 * L_shape + 0.1 * L_joints
                            + 1e-4 * topo_reg + 1e-4 * gcn_reg)
                    loss = loss / 8   # gradient accumulation

                scaler.scale(loss).backward()

                if (step + 1) % 8 == 0:
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()

                raw_loss   = loss.item() * 8
                total_loss += raw_loss
                pose_std   = pose_pred.std().item()
                steps_done += 1

                # ── Stop-loss ────────────────────────────────────────────────
                if best_loss < float("inf") and \
                   raw_loss > args.loss_explosion_factor * best_loss:
                    stop_reason = "LOSS_EXPLOSION"
                    logger.warning(
                        f"Loss explosion: {raw_loss:.4f} > "
                        f"{args.loss_explosion_factor}x best ({best_loss:.4f}). Stopping."
                    )
                    break

                step_bar.set_postfix(
                    loss  = f"{raw_loss:.4f}",
                    std   = f"{pose_std:.3f}",
                    time  = hms(elapsed()),
                    left  = hms(max(0, remaining())),
                    refresh=False,
                )

            step_bar.close()

            if stop_reason in ("LOSS_EXPLOSION", "TIME_BUDGET"):
                break

            # ── Collapse guard ───────────────────────────────────────────────
            if pose_std < 0.02 and epoch > 2:
                stop_reason = "COLLAPSE"
                logger.warning("Pose collapse detected (pose_std < 0.02). Stopping.")
                break

            avg_loss = total_loss / max(steps_done, 1)
            if avg_loss < best_loss:
                best_loss = avg_loss

            # ── Validation ──────────────────────────────────────────────────
            model.eval()
            pa_scores = []
            with torch.no_grad():
                for img, pose_gt, shape_gt in tqdm(
                    val_loader, desc="  Val",
                    leave=False, ncols=100, colour="yellow"
                ):
                    img      = img.to(device)
                    pose_gt  = pose_gt.to(device)
                    shape_gt = shape_gt.to(device)

                    pred       = model(img)
                    pose_pred  = pred[:, :48]
                    shape_pred = pred[:, 48:58]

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
                    pa_scores.append(compute_pa_mpjpe(out_pred.joints, out_gt.joints))

            mean_pa = float(np.mean(pa_scores))
            cur_lr  = optimizer.param_groups[0]["lr"]
            scheduler.step(mean_pa)

            # ── Log ─────────────────────────────────────────────────────────
            e_now = elapsed()
            rec   = {
                "epoch":     epoch,
                "avg_loss":  round(avg_loss, 6),
                "pa_mpjpe":  round(mean_pa,  6),
                "best_pa":   round(best_pa,  6),
                "lr":        cur_lr,
                "pose_std":  round(pose_std, 4),
                "elapsed":   hms(e_now),
                "remaining": hms(max(0, remaining())),
            }
            jlog(json_fp, rec)
            logger.info(
                f"[Ep {epoch:03d}]  loss={avg_loss:.4f}  "
                f"PA={mean_pa:.4f}  best={best_pa:.4f}  "
                f"lr={cur_lr:.2e}  "
                f"elapsed={hms(e_now)}  left={hms(max(0, remaining()))}"
            )

            epoch_bar.set_postfix(
                PA      = f"{mean_pa:.4f}",
                best    = f"{best_pa:.4f}",
                loss    = f"{avg_loss:.4f}",
                elapsed = hms(e_now),
                refresh = True,
            )

            # ── Per-epoch checkpoint ─────────────────────────────────────────
            save_ckpt(
                os.path.join(ckpt_dir, f"epoch_{epoch:03d}.pth"),
                epoch, model, optimizer, scaler,
                mean_pa, best_pa, e_now,
            )

            # ── Best model ───────────────────────────────────────────────────
            if mean_pa < best_pa:
                best_pa    = mean_pa
                no_improve = 0
                save_ckpt(
                    os.path.join(ckpt_dir, "best_model.pth"),
                    epoch, model, optimizer, scaler,
                    mean_pa, best_pa, e_now, note="best",
                )
                logger.info(f"  ✔ New best  PA={best_pa:.4f}  → checkpoints/best_model.pth")
            else:
                no_improve += 1
                logger.info(f"  No improve {no_improve}/{args.patience}")

            # ── Early stopping ───────────────────────────────────────────────
            if no_improve >= args.patience:
                stop_reason = "EARLY_STOP"
                logger.info(f"Early stopping: no improvement for {args.patience} epochs.")
                break

    except KeyboardInterrupt:
        stop_reason = "INTERRUPTED"
        logger.warning("\nCtrl-C — saving recovery checkpoint ...")
        save_ckpt(
            os.path.join(ckpt_dir, f"interrupted_epoch_{epoch:03d}.pth"),
            epoch, model, optimizer, scaler,
            float("inf"), best_pa, elapsed(), note="interrupted",
        )
        logger.info("Saved. Re-run the same command to resume automatically.")

    # ── Summary ──────────────────────────────────────────────────────────────
    epoch_bar.close()
    e_final = elapsed()
    summary = {
        "SUMMARY": {
            "stop_reason":   stop_reason or "COMPLETED",
            "final_epoch":   epoch,
            "best_pa_mpjpe": round(best_pa, 6),
            "total_time":    hms(e_final),
            "total_seconds": round(e_final, 1),
        }
    }
    jlog(json_fp, summary)
    logger.info("=" * 60)
    logger.info(f"Stop reason   : {stop_reason or 'COMPLETED'}")
    logger.info(f"Best PA-MPJPE : {best_pa:.4f}")
    logger.info(f"Wall time     : {hms(e_final)}")
    logger.info(f"TXT  log → {log_txt}")
    logger.info(f"JSON log → {json_fp}")
    logger.info("=" * 60)


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Data
    parser.add_argument("--data_root",   type=str,   default="data/FreiHAND/training")
    parser.add_argument("--mano_path",   type=str,   default="data/MANO/mano_v1_2/models")
    parser.add_argument("--max_samples", type=int,   default=5000)
    parser.add_argument("--epochs",      type=int,   default=50,
                        help="Hard ceiling — time budget / early stop fires first")

    # Model
    parser.add_argument("--K", type=int,   default=16,
                        help="MANO template tokens  (try 8, 16, 32)")
    parser.add_argument("--N", type=int,   default=4,
                        help="Decoder layers        (try 2, 4, 6)")

    # Optimiser
    parser.add_argument("--lr", type=float, default=1e-4)

    # Time budget
    parser.add_argument("--time_budget_hours", type=float, default=4.5,
                        help="Stop after N hours (default 4.5 ≈ 4-5 h window)")

    # Stop-loss
    parser.add_argument("--loss_explosion_factor", type=float, default=10.0,
                        help="Stop if loss > N × best-seen loss")

    # Early stopping
    parser.add_argument("--patience", type=int, default=5,
                        help="Stop if PA-MPJPE doesn't improve for N epochs")

    args = parser.parse_args()
    train(args)
