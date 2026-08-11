"""
Paired dataset loader: (degraded image, ground-truth image).

Confirmed KLA dataset layout (train split):

    train/
      GT/         001314.npy  002909.npy  ...   (3200 files)
      NoisyLR/    001314.npy  002909.npy  ...   (3200 files, same filenames)

Files are .npy arrays, not standard images -- loaded with np.load(), not PIL.
Pairing is by identical filename across the two folders.

Value range / dtype of the .npy arrays is auto-detected per-array (see
_load_array below): uint8 -> /255, uint16 -> /65535, float already <=1.5 max
-> used as-is, float with a larger range -> min-max normalized. If your
actual arrays don't fit one of these cases, tell me the dtype/min/max from
running the diagnostic block at the bottom of this file and I'll adjust.

Falls back to legacy image-file layouts (PNG/JPG in degraded/ground_truth
or suffix-named files) if no GT/NoisyLR folders are found, so this also
still works if you test with older sample data.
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
ARRAY_EXTENSIONS = (".npy",)


def _list_files(folder, extensions):
    files = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(folder, f"*{ext}")))
    return sorted(files)


def _discover_pairs(root):
    root = Path(root)

    # Primary: confirmed KLA layout -- GT/ + NoisyLR/, .npy files
    gt_dir = root / "GT"
    noisy_dir = root / "NoisyLR"
    if gt_dir.is_dir() and noisy_dir.is_dir():
        gt_files = {Path(f).stem: f for f in _list_files(str(gt_dir), ARRAY_EXTENSIONS)}
        noisy_files = {Path(f).stem: f for f in _list_files(str(noisy_dir), ARRAY_EXTENSIONS)}
        common = sorted(set(gt_files) & set(noisy_files))
        pairs = [(noisy_files[k], gt_files[k]) for k in common]
        if pairs:
            return pairs

    # Fallback A: paired image folders (degraded/ + ground_truth/)
    degraded_dir = root / "degraded"
    gt_dir2 = root / "ground_truth"
    if degraded_dir.is_dir() and gt_dir2.is_dir():
        deg_files = {Path(f).stem: f for f in _list_files(str(degraded_dir), IMG_EXTENSIONS)}
        gt_files = {Path(f).stem: f for f in _list_files(str(gt_dir2), IMG_EXTENSIONS)}
        common = sorted(set(deg_files) & set(gt_files))
        pairs = [(deg_files[k], gt_files[k]) for k in common]
        if pairs:
            return pairs

    # Fallback B: single folder, suffix-based image naming
    all_files = _list_files(str(root), IMG_EXTENSIONS)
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
    return [(deg_candidates[k], gt_candidates[k]) for k in common]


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
        if str(path).endswith(".npy"):
            return self._load_array(path)
        img = Image.open(path).convert("L")
        arr = np.array(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0)  # (1, H, W)

    @staticmethod
    def _load_array(path):
        """
        Loads a .npy array and normalizes to [0, 1] float32.
        Handles common dtype/range cases defensively since the exact
        format wasn't confirmed ahead of time:
          - uint8            -> divide by 255
          - uint16           -> divide by 65535
          - float, max<=1.5  -> assume already in [0,1], used as-is
          - float, larger    -> min-max normalized to [0,1]
        Squeezes any singleton channel dim so shape is always (H, W)
        before being unsqueezed to (1, H, W).
        """
        arr = np.load(path)
        arr = np.squeeze(arr)  # drop (H,W,1) or (1,H,W) style singleton dims

        if arr.dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        elif arr.dtype == np.uint16:
            arr = arr.astype(np.float32) / 65535.0
        else:
            arr = arr.astype(np.float32)
            amax = float(arr.max()) if arr.size > 0 else 1.0
            amin = float(arr.min()) if arr.size > 0 else 0.0
            if amax > 1.5:  # not already normalized
                if amax > amin:
                    arr = (arr - amin) / (amax - amin)
                else:
                    arr = np.zeros_like(arr)

        arr = np.clip(arr, 0.0, 1.0)
        return torch.from_numpy(arr).float().unsqueeze(0)  # (1, H, W)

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

        # Raw diagnostic on the first pair's .npy files, before any
        # normalization -- confirms the dtype/shape/range assumptions
        # made in _load_array actually hold for this dataset.
        deg_path, gt_path = ds.pairs[0]
        for name, path in [("NoisyLR", deg_path), ("GT", gt_path)]:
            if str(path).endswith(".npy"):
                raw = np.load(path)
                print(f"{name} raw: shape={raw.shape}, dtype={raw.dtype}, "
                      f"min={raw.min():.4f}, max={raw.max():.4f}")

        deg, gt = ds[0]
        print(f"After loading+normalizing -- degraded (upsampled): {deg.shape} "
              f"[min={deg.min():.3f}, max={deg.max():.3f}], "
              f"gt: {gt.shape} [min={gt.min():.3f}, max={gt.max():.3f}]")
    except RuntimeError as e:
        print(e)