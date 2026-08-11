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

from model import RestorationUNet
from losses import RestorationLoss, ssim as ssim_fn
from dataset import RestorationDataset


PRESETS = {
    "local": dict(base=32, patch_size=96, batch_size=2, grad_accum_steps=4,
                  use_amp=True, use_checkpointing=True, num_workers=2),
    "cloud": dict(base=64, patch_size=192, batch_size=8, grad_accum_steps=1,
                  use_amp=True, use_checkpointing=False, num_workers=4),
}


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

    loss_fn = RestorationLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp)

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_ssim = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        optimizer.zero_grad()

        for step, (deg, gt) in enumerate(train_loader):
            deg, gt = deg.to(device), gt.to(device)

            with torch.cuda.amp.autocast(enabled=args.use_amp):
                pred = model(deg)
                loss, _ = loss_fn(pred, gt)
                loss = loss / args.grad_accum_steps

            scaler.scale(loss).backward()

            if (step + 1) % args.grad_accum_steps == 0:
                # Unscale before clipping so the max-norm is measured on
                # real gradient magnitudes, not the AMP-scaled ones.
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            loss_value = loss.item() * args.grad_accum_steps
            if not torch.isfinite(torch.tensor(loss_value)):
                print(f"  [warning] non-finite loss at epoch {epoch} step {step}, skipping batch")
                optimizer.zero_grad()
                continue
            running_loss += loss_value

        scheduler.step()
        avg_loss = running_loss / len(train_loader)

        # Validation
        model.eval()
        val_ssim, val_psnr = 0.0, 0.0
        with torch.no_grad():
            for deg, gt in val_loader:
                deg, gt = deg.to(device), gt.to(device)
                pred = model(deg).clamp(0, 1)
                val_ssim += ssim_fn(pred, gt).item()
                val_psnr += psnr(pred, gt)
        val_ssim /= len(val_loader)
        val_psnr /= len(val_loader)

        dt = time.time() - t0
        print(f"[Epoch {epoch}/{args.epochs}] loss={avg_loss:.4f} "
              f"val_SSIM={val_ssim:.4f} val_PSNR={val_psnr:.2f}dB "
              f"time={dt:.1f}s lr={scheduler.get_last_lr()[0]:.2e}")

        if val_ssim > best_ssim:
            best_ssim = val_ssim
            ckpt_path = os.path.join(args.checkpoint_dir, "best_model.pt")
            torch.save(model.state_dict(), ckpt_path)
            print(f"  -> New best SSIM ({best_ssim:.4f}), saved to {ckpt_path}")

        if epoch % args.save_every == 0:
            torch.save(model.state_dict(),
                       os.path.join(args.checkpoint_dir, f"epoch_{epoch}.pt"))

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