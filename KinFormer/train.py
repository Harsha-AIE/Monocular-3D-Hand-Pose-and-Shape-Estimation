# train.py  — Project 4  (upgraded)
# New features vs previous version:
#   ✅ Wall-clock time budget (--time_budget_hours, default 4.5 hrs)
#      → graceful stop + checkpoint at budget expiry
#   ✅ Early stopping on val PA-MPJPE (--patience, default 5 epochs)
#   ✅ Stop-loss: halts if train loss explodes > --loss_explosion_factor×best
#   ✅ Collapse guard: stops if pose_std < 0.02 after epoch 2
#   ✅ Rich tqdm bars:
#      – inner bar: step progress + live loss / pose_std / elapsed / ETA
#      – outer bar: epoch progress + best PA-MPJPE / time used
#   ✅ Structured JSON + human-readable TXT log files per run
#   ✅ Robust interrupt / resume:
#      – Ctrl-C saves "interrupted_epoch_N.pth" with full state
#      – On next run, auto-resumes from latest checkpoint (any .pth)
#      – Scaler state, best_pa, elapsed_time all persisted across resume
#   ✅ Best-model checkpoint saved separately (best_model.pth)
#   ✅ LR scheduler (ReduceLROnPlateau on val PA-MPJPE)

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

from dataset import FreiHANDDataset
from hamer_model import build_model
from mano_layer import load_mano


# =============================================================================
# Logging setup
# =============================================================================

def setup_logging(log_dir: str, arch: str):
    os.makedirs(log_dir, exist_ok=True)
    ts     = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_fp = os.path.join(log_dir, f"train_{arch}_{ts}.txt")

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

    logger.info(f"Log file: {log_fp}")
    return logger, log_fp


def append_json_log(json_fp: str, record: dict):
    with open(json_fp, "a") as f:
        f.write(json.dumps(record) + "\n")


# =============================================================================
# PA-MPJPE
# =============================================================================

def compute_pa_mpjpe(pred, gt):
    B = pred.shape[0]
    errors = []
    for b in range(B):
        X  = pred[b].cpu().numpy()
        Y  = gt[b].cpu().numpy()
        X0 = X - X.mean(0)
        Y0 = Y - Y.mean(0)
        U, _, Vt = np.linalg.svd(X0.T @ Y0)
        R        = U @ Vt
        error    = np.sqrt(((X0 @ R - Y0) ** 2).sum(axis=1)).mean()
        errors.append(error)
    return float(np.mean(errors))


# =============================================================================
# Helpers
# =============================================================================

def fmt_time(seconds: float) -> str:
    return str(datetime.timedelta(seconds=int(seconds)))


def save_checkpoint(path, epoch, model, optimizer, scaler,
                    arch, pa_mpjpe, elapsed, best_pa, stop_reason=""):
    torch.save({
        "epoch":       epoch,
        "arch":        arch,
        "model":       model.state_dict(),
        "optimizer":   optimizer.state_dict(),
        "scaler":      scaler.state_dict(),
        "pa_mpjpe":    pa_mpjpe,
        "best_pa":     best_pa,
        "elapsed":     elapsed,
        "stop_reason": stop_reason,
    }, path)


# =============================================================================
# Training
# =============================================================================

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_dir = f"checkpoints_{args.arch}"
    log_dir        = f"logs_{args.arch}"
    os.makedirs(checkpoint_dir, exist_ok=True)

    logger, log_txt = setup_logging(log_dir, args.arch)
    json_log_fp     = log_txt.replace(".txt", ".jsonl")

    logger.info(f"Device       : {device}")
    logger.info(f"Architecture : {args.arch}")
    logger.info(f"Time budget  : {args.time_budget_hours} h")
    logger.info(f"Max epochs   : {args.epochs}")
    logger.info(f"Patience     : {args.patience}")
    logger.info(str(vars(args)))

    # ── dataset ──────────────────────────────────────────────────────────────
    full_dataset = FreiHANDDataset(
        data_root=args.data_root,
        max_samples=args.max_samples,
    )
    val_size   = int(0.1 * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=1, shuffle=False,
                              num_workers=0)
    logger.info(f"Train={len(train_ds)}  Val={len(val_ds)}")

    # ── model / optimiser ────────────────────────────────────────────────────
    model = build_model(
        arch=args.arch,
        num_template_tokens=args.num_template_tokens,
        num_decoder_layers=args.num_decoder_layers,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler    = GradScaler()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, verbose=False
    )
    mano = load_mano(device=device, mano_model_path="data/MANO/mano_v1_2/models")

    # ── resume ───────────────────────────────────────────────────────────────
    start_epoch    = 0
    best_pa        = float("inf")
    best_loss      = float("inf")
    elapsed_before = 0.0
    no_improve     = 0

    ckpt_files = glob.glob(os.path.join(checkpoint_dir, "*.pth"))
    if ckpt_files:
        latest = max(ckpt_files, key=os.path.getctime)
        logger.info(f"Resuming from: {latest}")
        ckpt = torch.load(latest, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch    = ckpt.get("epoch", 0) + 1
        best_pa        = ckpt.get("best_pa", float("inf"))
        elapsed_before = ckpt.get("elapsed", 0.0)
        logger.info(f"Resumed epoch={start_epoch}  best_PA={best_pa:.4f}  "
                    f"prev_elapsed={fmt_time(elapsed_before)}")

    # ── time budget ──────────────────────────────────────────────────────────
    budget_seconds = args.time_budget_hours * 3600
    wall_start     = time.time()

    def elapsed_total():
        return elapsed_before + (time.time() - wall_start)

    def time_remaining():
        return budget_seconds - elapsed_total()

    # ── outer epoch bar ──────────────────────────────────────────────────────
    epoch_bar = tqdm(
        range(start_epoch, args.epochs),
        desc="Epochs",
        unit="ep",
        ncols=120,
        colour="cyan",
    )

    stop_reason = ""
    epoch       = start_epoch

    try:
        for epoch in epoch_bar:

            # ── time budget check ────────────────────────────────────────────
            if time_remaining() <= 0:
                stop_reason = "TIME_BUDGET"
                logger.info(f"Time budget exhausted after {fmt_time(elapsed_total())}. Stopping.")
                break

            model.train()
            optimizer.zero_grad()
            total_loss = 0.0
            pose_std   = 0.0
            steps_done = 0

            # ── inner step bar ───────────────────────────────────────────────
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
                if step % 50 == 0 and time_remaining() <= 60:
                    logger.warning("< 60 s remaining — exiting inner loop.")
                    stop_reason = "TIME_BUDGET"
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
                        global_orient=pose_pred[:, :3].float(),
                        hand_pose=pose_pred[:, 3:].float(),
                        betas=shape_pred.float(),
                    )
                    out_gt = mano(
                        global_orient=pose_gt[:, :3].float(),
                        hand_pose=pose_gt[:, 3:].float(),
                        betas=shape_gt.float(),
                    )
                    L_joints = torch.abs(out_pred.joints - out_gt.joints).mean()
                    loss     = L_pose + 0.1 * L_shape + 0.1 * L_joints

                    if args.arch == "metro_topology":
                        topo_reg = sum(
                            layer.topo_bias.M.pow(2).mean()
                            for layer in model.decoder_layers
                            if hasattr(layer, "topo_bias")
                        )
                        loss = loss + 1e-4 * topo_reg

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

                # ── stop-loss guard ──────────────────────────────────────────
                if best_loss < float("inf") and raw_loss > args.loss_explosion_factor * best_loss:
                    stop_reason = "LOSS_EXPLOSION"
                    logger.warning(
                        f"Loss explosion: {raw_loss:.4f} > "
                        f"{args.loss_explosion_factor}x best ({best_loss:.4f}). Stopping."
                    )
                    break

                step_bar.set_postfix(
                    loss   = f"{raw_loss:.4f}",
                    std    = f"{pose_std:.3f}",
                    time   = fmt_time(elapsed_total()),
                    left   = fmt_time(max(0, time_remaining())),
                    refresh= False,
                )

            step_bar.close()

            if stop_reason in ("LOSS_EXPLOSION", "TIME_BUDGET"):
                break

            # ── collapse guard ───────────────────────────────────────────────
            if pose_std < 0.02 and epoch > 2:
                stop_reason = "COLLAPSE"
                logger.warning("Pose collapse detected (std < 0.02). Stopping.")
                break

            avg_loss = total_loss / max(steps_done, 1)
            if avg_loss < best_loss:
                best_loss = avg_loss

            # ── validation ──────────────────────────────────────────────────
            model.eval()
            pa_scores = []
            with torch.no_grad():
                for img, pose_gt, shape_gt in tqdm(
                    val_loader, desc="  Val", leave=False,
                    ncols=100, colour="yellow"
                ):
                    img      = img.to(device)
                    pose_gt  = pose_gt.to(device)
                    shape_gt = shape_gt.to(device)

                    pred       = model(img)
                    pose_pred  = pred[:, :48]
                    shape_pred = pred[:, 48:58]

                    out_pred = mano(
                        global_orient=pose_pred[:, :3].float(),
                        hand_pose=pose_pred[:, 3:].float(),
                        betas=shape_pred.float(),
                    )
                    out_gt = mano(
                        global_orient=pose_gt[:, :3].float(),
                        hand_pose=pose_gt[:, 3:].float(),
                        betas=shape_gt.float(),
                    )
                    pa_scores.append(compute_pa_mpjpe(out_pred.joints, out_gt.joints))

            mean_pa = float(np.mean(pa_scores))
            cur_lr  = optimizer.param_groups[0]["lr"]
            scheduler.step(mean_pa)

            # ── log ─────────────────────────────────────────────────────────
            elapsed_now = elapsed_total()
            log_record  = {
                "epoch":     epoch,
                "avg_loss":  round(avg_loss, 6),
                "pa_mpjpe":  round(mean_pa,  6),
                "best_pa":   round(best_pa,  6),
                "lr":        cur_lr,
                "pose_std":  round(pose_std, 4),
                "elapsed_s": round(elapsed_now, 1),
                "elapsed":   fmt_time(elapsed_now),
                "remaining": fmt_time(max(0, time_remaining())),
            }
            append_json_log(json_log_fp, log_record)
            logger.info(
                f"[Ep {epoch:03d}] loss={avg_loss:.4f}  PA={mean_pa:.4f}  "
                f"best={best_pa:.4f}  lr={cur_lr:.2e}  "
                f"elapsed={fmt_time(elapsed_now)}  left={fmt_time(max(0, time_remaining()))}"
            )

            epoch_bar.set_postfix(
                PA      = f"{mean_pa:.4f}",
                best    = f"{best_pa:.4f}",
                loss    = f"{avg_loss:.4f}",
                elapsed = fmt_time(elapsed_now),
                refresh = True,
            )

            # ── per-epoch checkpoint ─────────────────────────────────────────
            save_checkpoint(
                os.path.join(checkpoint_dir, f"epoch_{epoch}.pth"),
                epoch, model, optimizer, scaler,
                args.arch, mean_pa, elapsed_now, best_pa,
            )

            # ── best model ───────────────────────────────────────────────────
            if mean_pa < best_pa:
                best_pa    = mean_pa
                no_improve = 0
                best_path  = os.path.join(checkpoint_dir, "best_model.pth")
                save_checkpoint(
                    best_path, epoch, model, optimizer, scaler,
                    args.arch, mean_pa, elapsed_now, best_pa, "best",
                )
                logger.info(f"  ✔ New best PA={best_pa:.4f} → {best_path}")
            else:
                no_improve += 1
                logger.info(f"  No improve {no_improve}/{args.patience}")

            # ── early stopping ───────────────────────────────────────────────
            if no_improve >= args.patience:
                stop_reason = "EARLY_STOP"
                logger.info(f"Early stopping after {args.patience} epochs without improvement.")
                break

    except KeyboardInterrupt:
        stop_reason = "KEYBOARD_INTERRUPT"
        logger.warning("\nInterrupted — saving recovery checkpoint ...")
        intr_path = os.path.join(checkpoint_dir, f"interrupted_epoch_{epoch}.pth")
        save_checkpoint(
            intr_path, epoch, model, optimizer, scaler,
            args.arch, float("inf"), elapsed_total(), best_pa, "interrupted",
        )
        logger.info(f"Saved → {intr_path}")
        logger.info("Re-run the same command to resume automatically.")

    # ── summary ──────────────────────────────────────────────────────────────
    epoch_bar.close()
    elapsed_final = elapsed_total()
    summary = {
        "SUMMARY": {
            "stop_reason":   stop_reason or "COMPLETED",
            "final_epoch":   epoch,
            "best_pa_mpjpe": round(best_pa, 6),
            "total_elapsed": fmt_time(elapsed_final),
            "total_seconds": round(elapsed_final, 1),
        }
    }
    append_json_log(json_log_fp, summary)

    logger.info("=" * 60)
    logger.info(f"Stop reason   : {stop_reason or 'COMPLETED'}")
    logger.info(f"Best PA-MPJPE : {best_pa:.4f}")
    logger.info(f"Wall time     : {fmt_time(elapsed_final)}")
    logger.info(f"TXT log  → {log_txt}")
    logger.info(f"JSON log → {json_log_fp}")
    logger.info("=" * 60)


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Data
    parser.add_argument("--data_root",   type=str, default="data/FreiHAND/training")
    parser.add_argument("--max_samples", type=int, default=5000)
    parser.add_argument("--epochs",      type=int, default=50,
                        help="Hard epoch ceiling (time/early-stop fires first)")

    # Architecture
    parser.add_argument("--arch", type=str, default="metro_topology",
                        choices=["baseline", "metro", "metro_topology"])
    parser.add_argument("--num_template_tokens", type=int, default=16)
    parser.add_argument("--num_decoder_layers",  type=int, default=4)

    # Optimiser
    parser.add_argument("--lr", type=float, default=1e-4)

    # Time budget  ← capped at 4.5 h by default
    parser.add_argument("--time_budget_hours", type=float, default=4.5,
                        help="Graceful stop after N hours (4.5 = ~4-5 h window)")

    # Stop-loss
    parser.add_argument("--loss_explosion_factor", type=float, default=10.0,
                        help="Stop if loss > factor × best-seen loss")

    # Early stopping
    parser.add_argument("--patience", type=int, default=5,
                        help="Stop if val PA-MPJPE doesn't improve for N epochs")

    args = parser.parse_args()
    train(args)