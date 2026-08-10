# KLA PS01 — AI-Based Restoration of Degraded Images

Residual U-Net for joint denoising (speckle + Gaussian) and super-resolution
(128→256 or 256→512) of grayscale semiconductor inspection images.

## Setup

```bash
pip install -r requirements.txt
```

## Project structure

```
model.py      # RestorationUNet — residual U-Net architecture
losses.py     # Charbonnier + SSIM + edge-gradient combined loss
dataset.py    # Paired dataset loader (degraded, ground truth)
train.py      # Training loop, local/cloud presets
infer.py      # Standalone inference script (submission-required)
requirements.txt
```

## ⚠️ Before training: check the dataset layout

`dataset.py` auto-detects one of two folder layouts (paired folders, or
suffix-based filenames in one folder). Run this first to confirm it finds
your actual downloaded data:

```bash
python dataset.py /path/to/downloaded/kla/data
```

If it reports "No image pairs found," open the dataset folder, check the
real naming convention, and adjust `_discover_pairs()` in `dataset.py`
accordingly (it's the only file that depends on KLA's exact file layout).

## Sanity-check the model and loss (run this on any machine, seconds)

```bash
python model.py
python losses.py
```

## Training

**Local (RTX 3050 4GB or similar):**
```bash
python train.py --data_root ./data --preset local --epochs 50
```

**Cloud (Kaggle T4/P100, 16GB+):**
```bash
python train.py --data_root ./data --preset cloud --epochs 100
```

Only the `--preset` flag changes between machines — everything else is
identical. Presets control base channel count, patch size, batch size,
gradient accumulation, and AMP; see `PRESETS` dict in `train.py`.

Best checkpoint (by validation SSIM) is saved to `checkpoints/best_model.pt`.

## Inference (this is what KLA will run)

```bash
python infer.py --input_dir /path/to/test_images \
                 --output_dir /path/to/outputs \
                 --weights ./checkpoints/best_model.pt \
                 --base 32
```

`--base` must match whatever `base` value the loaded weights were trained
with (32 if trained with `--preset local`, 64 if `--preset cloud`).

The script automatically infers each image's target output resolution as
2x its input resolution (matching the problem statement's 128→256 /
256→512 pairs) — no filename convention required.

## Design notes (for the PPT / Idea Description slide)

- **Residual learning**: the model predicts a correction on top of a
  bicubic-upsampled input rather than reconstructing the image from
  scratch. Keeps skip connections trivial and converges faster.
- **GroupNorm** instead of BatchNorm: stable at small batch sizes (needed
  for 4GB-GPU training) and doesn't wash out per-image noise statistics
  the way BatchNorm can.
- **No perceptual/VGG loss**: avoids hallucinating texture not present in
  the real signal — important for a defect-inspection context.
- **Combined loss** (Charbonnier + SSIM + edge) directly targets the
  "don't blur, don't ring" requirements and the SSIM/PSNR scoring metric.

## Known gaps to fill in yourself

- `dataset.py`'s folder-layout detection is a best guess — verify/adjust
  against the real downloaded dataset.
- No LPIPS computation is included yet (needed for Slide 6 results) — add
  the `lpips` pip package and a short eval script once you have a trained
  model and held-out test images.
- Gradient checkpointing is not wired into `model.py`'s forward pass; if
  the `local` preset still OOMs on your 3050, reduce `--patch_size` further
  (e.g. 64) or drop `--base` to 24 before adding checkpointing complexity.