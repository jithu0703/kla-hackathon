"""
Paired dataset loader: (degraded image, ground-truth image).

*** IMPORTANT -- READ BEFORE RUNNING ***
I have not been able to inspect KLA's actual dataset folder structure
(the Google Drive link requires manual download). This loader assumes
one of two common layouts and auto-detects which one is present:

  Layout A (paired folders):
      data/
        degraded/    0001.png  0002.png  ...
        ground_truth/0001.png  0002.png  ...
      -> matched by identical filename across the two folders.

  Layout B (single folder, suffix-based naming):
      data/
        0001_degraded.png   0001_gt.png
        0002_degraded.png   0002_gt.png
      -> matched by stripping the suffix and pairing by shared prefix.

Once you download the real dataset, open one folder and check which
pattern it matches (or tell me the exact structure and I'll adjust this
file in under a minute -- it's the only file likely to need a tweak).

Everything downstream (model, losses, training loop) is independent of
this and will not need to change.
"""
import os
import glob
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
from PIL import Image


IMG_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def _list_images(folder):
    files = []
    for ext in IMG_EXTENSIONS:
        files.extend(glob.glob(os.path.join(folder, f"*{ext}")))
    return sorted(files)


def _discover_pairs(root):
    root = Path(root)
    degraded_dir = root / "degraded"
    gt_dir = root / "ground_truth"

    pairs = []

    if degraded_dir.is_dir() and gt_dir.is_dir():
        # Layout A
        deg_files = {Path(f).stem: f for f in _list_images(str(degraded_dir))}
        gt_files = {Path(f).stem: f for f in _list_images(str(gt_dir))}
        common = sorted(set(deg_files) & set(gt_files))
        pairs = [(deg_files[k], gt_files[k]) for k in common]
        if pairs:
            return pairs

    # Layout B: single folder, suffix-based naming
    all_files = _list_images(str(root))
    deg_candidates = {}
    gt_candidates = {}
    for f in all_files:
        stem = Path(f).stem.lower()
        if "degraded" in stem or "_lr" in stem or "noisy" in stem:
            key = stem.replace("_degraded", "").replace("_lr", "").replace("_noisy", "")
            deg_candidates[key] = f
        elif "gt" in stem or "ground_truth" in stem or "_hr" in stem or "clean" in stem:
            key = stem.replace("_gt", "").replace("_ground_truth", "").replace("_hr", "").replace("_clean", "")
            gt_candidates[key] = f

    common = sorted(set(deg_candidates) & set(gt_candidates))
    pairs = [(deg_candidates[k], gt_candidates[k]) for k in common]
    return pairs


class RestorationDataset(Dataset):
    def __init__(self, root, patch_size=128, train=True, augment=True):
        self.pairs = _discover_pairs(root)
        if len(self.pairs) == 0:
            raise RuntimeError(
                f"No image pairs found under {root}. "
                f"Check the dataset layout against the docstring at the top of dataset.py "
                f"and adjust _discover_pairs() to match the real folder/file naming."
            )
        self.patch_size = patch_size
        self.train = train
        self.augment = augment

    def __len__(self):
        return len(self.pairs)

    def _load_gray(self, path):
        img = Image.open(path).convert("L")
        arr = np.array(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0)  # (1, H, W)

    def __getitem__(self, idx):
        deg_path, gt_path = self.pairs[idx]
        degraded = self._load_gray(deg_path)
        gt = self._load_gray(gt_path)

        target_h, target_w = gt.shape[-2], gt.shape[-1]

        # Bicubic-upsample the degraded image to ground-truth resolution.
        # This is done here so the model always receives matched spatial dims.
        degraded_up = F.interpolate(
            degraded.unsqueeze(0), size=(target_h, target_w),
            mode="bicubic", align_corners=False
        ).squeeze(0).clamp(0, 1)

        if self.train:
            degraded_up, gt = self._random_crop(degraded_up, gt, self.patch_size)
            if self.augment:
                degraded_up, gt = self._augment(degraded_up, gt)

        return degraded_up, gt

    @staticmethod
    def _random_crop(deg, gt, patch_size):
        _, h, w = gt.shape
        if h <= patch_size or w <= patch_size:
            # Image smaller than patch -- pad instead of crop.
            pad_h = max(0, patch_size - h)
            pad_w = max(0, patch_size - w)
            deg = F.pad(deg, (0, pad_w, 0, pad_h), mode="reflect")
            gt = F.pad(gt, (0, pad_w, 0, pad_h), mode="reflect")
            return deg, gt
        top = torch.randint(0, h - patch_size + 1, (1,)).item()
        left = torch.randint(0, w - patch_size + 1, (1,)).item()
        deg_crop = deg[:, top:top + patch_size, left:left + patch_size]
        gt_crop = gt[:, top:top + patch_size, left:left + patch_size]
        return deg_crop, gt_crop

    @staticmethod
    def _augment(deg, gt):
        # Random flips/90-degree rotations -- safe for grayscale structural data.
        if torch.rand(1).item() < 0.5:
            deg, gt = torch.flip(deg, dims=[-1]), torch.flip(gt, dims=[-1])
        if torch.rand(1).item() < 0.5:
            deg, gt = torch.flip(deg, dims=[-2]), torch.flip(gt, dims=[-2])
        k = torch.randint(0, 4, (1,)).item()
        if k > 0:
            deg, gt = torch.rot90(deg, k, dims=[-2, -1]), torch.rot90(gt, k, dims=[-2, -1])
        return deg, gt


if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else "./data"
    try:
        ds = RestorationDataset(root, patch_size=128)
        print(f"Found {len(ds)} pairs.")
        deg, gt = ds[0]
        print(f"Sample shapes -- degraded (upsampled): {deg.shape}, gt: {gt.shape}")
    except RuntimeError as e:
        print(e)