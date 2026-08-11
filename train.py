"""
Training script with two built-in presets:

  --preset local   -> RTX 3050 4GB: small patches, base=32, batch=2,
                       gradient accumulation, gradient checkpointing, AMP.
  --preset cloud    -> Kaggle T4/P100 (16GB): bigger patches, base=64,
                       larger batch, no checkpointing needed.

Usage:
  python train.py --data_root ./data --preset local
  python train.py --data_root ./data --preset cloud --epochs 100

Switching machines should never require editing this file -- only the
--preset flag (and --data_root if paths differ).
"""
import argparse
import os
import time

import torch
from torch.utils.data import DataLoader
from torch.utils.checkpoint import checkpoint_sequential
import lpips

from model import RestorationUNet
from losses import RestorationLoss, ssim as ssim_fn
from dataset import RestorationDataset


PRESETS = {
    "local": dict(base=32, patch_size=96, batch_size=2, grad_accum_steps=4,
                  use_amp=True, use_checkpointing=True, num_workers=2),
    "cloud": dict(base=64, patch_size=192, batch_size=8, grad_accum_steps=1,
                  use_amp=True, use_checkpointing=False, num_workers=4),
}


def unwrap(model):
    """
    Returns the underlying model, stripping DataParallel's wrapper if
    present. ALWAYS use this when saving/loading state_dict -- otherwise
    checkpoints trained with --multi_gpu get an extra "module." prefix on
    every key, and infer.py (which never wraps in DataParallel) will fail
    to load them.
    """
    return model.module if hasattr(model, "module") else model


def psnr(pred, target, data_range=1.0):
    mse = torch.mean((pred - target) ** 2)
    if mse.item() == 0:
        return float("inf")
    return 10 * torch.log10((data_range ** 2) / mse).item()


def train(args):
    cfg = PRESETS[args.preset]
    for k, v in cfg.items():
        if getattr(args, k, None) is None:
            setattr(args, k, v)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | preset: {args.preset} | config: {cfg}")

    train_ds = RestorationDataset(args.data_root, patch_size=args.patch_size, train=True)
    n_val = max(1, int(0.1 * len(train_ds)))
    n_train = len(train_ds) - n_val
    train_subset, val_subset = torch.utils.data.random_split(
        train_ds, [n_train, n_val], generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, pin_memory=(device == "cuda"))
    val_loader = DataLoader(val_subset, batch_size=1, shuffle=False,
                             num_workers=args.num_workers, pin_memory=(device == "cuda"))

    model = RestorationUNet(in_ch=1, base=args.base).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,}")

    n_gpus = torch.cuda.device_count()
    if args.multi_gpu and device == "cuda" and n_gpus > 1:
        print(f"Using DataParallel across {n_gpus} GPUs. "
              f"Note: expect ~1.3-1.6x speedup, not {n_gpus}x -- DataParallel "
              f"has real scatter/gather overhead. Make sure --batch_size is "
              f"large enough that each GPU still gets a full-sized share "
              f"(e.g. batch_size=16 for 2 GPUs at the per-GPU batch=8 you'd "
              f"use on one).")
        model = torch.nn.DataParallel(model)
    elif args.multi_gpu:
        print(f"--multi_gpu requested but only {n_gpus} GPU(s) visible on "
              f"device={device} -- continuing on a single device.")

    loss_fn = RestorationLoss().to(device)

    print("Loading LPIPS metric (AlexNet backbone) for validation logging...")
    lpips_model = lpips.LPIPS(net='alex').to(device)
    lpips_model.eval()
    for p in lpips_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # Short linear LR warmup before cosine annealing. Pairs with the
    # zero-initialized residual head in model.py: right as that head starts
    # moving away from zero and gradients begin reaching the upstream U-Net
    # layers, a too-large LR from step 1 is a common cause of exactly the
    # kind of gradual divergence that leads to non-finite weights a bit into
    # training (rather than an immediate crash).
    warmup_epochs = max(1, round(0.05 * args.epochs))
    warmup_sched = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, total_iters=warmup_epochs)
    cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs - warmup_epochs))
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_epochs])

    scaler = torch.amp.GradScaler(device, enabled=args.use_amp)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_ssim = -1.0
    start_epoch = 1

    if args.resume:
        if not os.path.isfile(args.resume):
            raise FileNotFoundError(f"--resume checkpoint not found: {args.resume}")
        print(f"Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        if "model" in ckpt:
            # Full training-state checkpoint (saved as last_full_state.pt below)
            unwrap(model).load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            scaler.load_state_dict(ckpt["scaler"])
            best_ssim = ckpt.get("best_ssim", -1.0)
            start_epoch = ckpt.get("epoch", 0) + 1
            print(f"  Resumed at epoch {start_epoch}, best_ssim so far: {best_ssim:.4f}")
        else:
            # Plain weights-only checkpoint (e.g. best_model.pt) -- model
            # weights only, optimizer/scheduler restart fresh. Use this if
            # you don't have a last_full_state.pt (e.g. the run crashed
            # before this feature existed).
            unwrap(model).load_state_dict(ckpt)
            print("  Loaded model weights only (no optimizer/scheduler state "
                  "found in this checkpoint) -- training continues with a "
                  "fresh optimizer and scheduler.")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        optimizer.zero_grad()

        for step, (deg, gt) in enumerate(train_loader):
            deg, gt = deg.to(device), gt.to(device)

            with torch.amp.autocast(device, enabled=args.use_amp):
                pred = model(deg)

            # Loss computed OUTSIDE autocast, forced to real fp32. Merely
            # calling .float() on a tensor is NOT enough to protect it if
            # this code runs inside an active autocast region -- autocast
            # intercepts eligible ops (conv2d, used throughout SSIM/edge
            # loss) and casts them back to fp16 regardless of the tensor's
            # declared dtype. SSIM's variance term (E[x^2] - E[x]^2, a
            # subtraction of close numbers) is exactly the kind of op that
            # silently breaks under fp16 rounding -- explicitly disabling
            # autocast here, not just casting tensors, is what actually
            # fixes it.
            with torch.amp.autocast(device, enabled=False):
                loss, _ = loss_fn(pred.float(), gt.float())

            # Check BEFORE backward() -- this is the critical ordering fix.
            # Calling backward() on a non-finite loss injects NaN into the
            # model's .grad buffers immediately; by the time we checked
            # loss.item() afterward (the old code), the damage was already
            # done and an optimizer step could apply it, permanently
            # corrupting the model's weights (which then makes every future
            # forward pass NaN forever -- exactly the unbroken chain of
            # failures this fixes).
            if not torch.isfinite(loss):
                print(f"  [warning] non-finite loss at epoch {epoch} step {step}, "
                      f"skipping batch before backward()")
                optimizer.zero_grad(set_to_none=True)
                continue

            loss_scaled = loss / args.grad_accum_steps
            scaler.scale(loss_scaled).backward()

            if (step + 1) % args.grad_accum_steps == 0:
                # Unscale before clipping so the max-norm is measured on
                # real gradient magnitudes, not the AMP-scaled ones.
                scaler.unscale_(optimizer)
                total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                # Second safety check: if a NaN/Inf gradient slipped through,
                # clip_grad_norm_'s total_norm itself will be non-finite.
                # However, scaler.unscale_() already detected these Infs and
                # scaler.step() will safely ignore the update on its own.
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += loss.item()

        scheduler.step()
        avg_loss = running_loss / len(train_loader)

        # Extra safety net: verify the model's weights are still finite
        # before validating/saving. With the ordering fix above this
        # shouldn't trigger, but if it ever does, roll back to the last
        # known-good checkpoint instead of validating/saving a broken
        # model and silently wasting the rest of the run.
        weights_ok = all(torch.isfinite(p).all() for p in model.parameters())
        if not weights_ok:
            print(f"  [ERROR] Model weights became non-finite during epoch {epoch}. "
                  f"Rolling back to last checkpoint and skipping this epoch's "
                  f"validation/save.")
            fallback_path = os.path.join(args.checkpoint_dir, "best_model.pt")
            if os.path.isfile(fallback_path):
                unwrap(model).load_state_dict(torch.load(fallback_path, map_location=device))
                print(f"  Rolled back to {fallback_path}")
                # Also reset optimizer momentum. Without this, AdamW's
                # exp_avg/exp_avg_sq buffers still reflect the diverged
                # trajectory that caused this rollback -- applying that
                # stale momentum to the restored (good) weights on the very
                # next step can walk them right back into the same
                # instability. Scheduler/LR position is left untouched.
                for state in optimizer.state.values():
                    if "exp_avg" in state:
                        state["exp_avg"].zero_()
                    if "exp_avg_sq" in state:
                        state["exp_avg_sq"].zero_()
                    if "step" in state:
                        if torch.is_tensor(state["step"]):
                            state["step"].zero_()
                        else:
                            state["step"] = 0
                print("  Reset optimizer momentum (kept LR schedule position).")
            else:
                raise RuntimeError(
                    "Model weights are non-finite and no checkpoint exists to "
                    "roll back to. Stop and lower --lr before retrying."
                )
            continue

        # Validation
        model.eval()
        val_ssim, val_psnr, val_lpips = 0.0, 0.0, 0.0
        with torch.no_grad():
            for deg, gt in val_loader:
                deg, gt = deg.to(device), gt.to(device)
                pred = model(deg).clamp(0, 1)
                val_ssim += ssim_fn(pred, gt).item()
                val_psnr += psnr(pred, gt)
                # LPIPS expects 3-channel input; our images are grayscale
                # (B,1,H,W) in [0,1] -- replicate to 3ch, normalize=True lets
                # us pass [0,1] directly instead of LPIPS's usual [-1,1].
                pred_rgb = pred.repeat(1, 3, 1, 1)
                gt_rgb = gt.repeat(1, 3, 1, 1)
                val_lpips += lpips_model(pred_rgb, gt_rgb, normalize=True).item()
        val_ssim /= len(val_loader)
        val_psnr /= len(val_loader)
        val_lpips /= len(val_loader)

        dt = time.time() - t0
        print(f"[Epoch {epoch}/{args.epochs}] loss={avg_loss:.4f} "
              f"val_SSIM={val_ssim:.4f} val_PSNR={val_psnr:.2f}dB "
              f"val_LPIPS={val_lpips:.4f} "
              f"time={dt:.1f}s lr={scheduler.get_last_lr()[0]:.2e}")

        if val_ssim > best_ssim:
            best_ssim = val_ssim
            ckpt_path = os.path.join(args.checkpoint_dir, "best_model.pt")
            torch.save(unwrap(model).state_dict(), ckpt_path)
            print(f"  -> New best SSIM ({best_ssim:.4f}), saved to {ckpt_path}")

        if epoch % args.save_every == 0:
            torch.save(unwrap(model).state_dict(),
                       os.path.join(args.checkpoint_dir, f"epoch_{epoch}.pt"))

        # Full resumable state, overwritten every epoch (small + lets you
        # continue with optimizer/scheduler/scaler state intact via --resume,
        # rather than restarting those from scratch).
        torch.save({
            "epoch": epoch,
            "model": unwrap(model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_ssim": best_ssim,
        }, os.path.join(args.checkpoint_dir, "last_full_state.pt"))

    print(f"Training complete. Best val SSIM: {best_ssim:.4f}")
    print(f"Best model saved at: {os.path.join(args.checkpoint_dir, 'best_model.pt')}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--preset", type=str, choices=["local", "cloud"], default="local")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--checkpoint_dir", type=str, default="./checkpoints")
    p.add_argument("--save_every", type=int, default=10)
    p.add_argument("--multi_gpu", action="store_true",
                    help="Use DataParallel across all visible GPUs. Bump "
                         "--batch_size accordingly (e.g. double it for 2 "
                         "GPUs) so each GPU still gets a full per-GPU batch "
                         "-- otherwise the parallelism overhead isn't worth it.")
    p.add_argument("--resume", type=str, default=None,
                    help="Path to a checkpoint to resume from. Accepts either "
                         "last_full_state.pt (restores optimizer/scheduler/scaler "
                         "too) or a weights-only file like best_model.pt (restarts "
                         "optimizer/scheduler fresh).")

    # Optional overrides -- if omitted, values come from the chosen preset.
    p.add_argument("--base", type=int, default=None)
    p.add_argument("--patch_size", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--grad_accum_steps", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)