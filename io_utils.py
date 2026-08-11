"""
Shared loading logic for KLA's .npy image arrays.

Confirmed from real data (train split):
  NoisyLR: float32, values can fall slightly OUTSIDE [0,1]
           (observed min=-0.0026, max=1.3258) -- this overshoot is itself
           a signal of where speckle noise hit, not something to discard.
  GT:      float32, cleanly in [0,1].

IMPORTANT: we deliberately do NOT clip float arrays that are already
roughly in [0,1] with mild overshoot. Clipping at load time would erase
exactly the signal (out-of-range pixels) the model needs to learn to
correct -- see the problem statement's note that speckle noise pushes
pixel values outside the true range. We only rescale when data is
clearly in a different scale entirely (e.g. still 0-255 as float, or a
raw sensor range), and only clip right before saving/visualizing output.
"""
import numpy as np
import torch


def load_array(path):
    """
    Loads a .npy array as a (1, H, W) float32 tensor.

    - uint8            -> divide by 255 (exact rescale, safe to do always)
    - uint16           -> divide by 65535
    - float, roughly in [0,1] (allowing mild over/undershoot from noise)
                       -> used AS-IS, no clipping
    - float, clearly outside that range (e.g. 0-255 scale, or arbitrary
      sensor units) -> min-max normalized to [0,1]
    """
    arr = np.load(path)
    arr = np.squeeze(arr)  # drop (H,W,1) / (1,H,W) singleton dims

    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    elif arr.dtype == np.uint16:
        arr = arr.astype(np.float32) / 65535.0
    else:
        arr = arr.astype(np.float32)
        amax = float(arr.max()) if arr.size > 0 else 1.0
        amin = float(arr.min()) if arr.size > 0 else 0.0
        # Threshold chosen loosely above 1.0 to allow for noise overshoot
        # (observed up to ~1.33) without triggering on it. Only rescale if
        # the data is unambiguously on a different scale.
        if amax > 2.0 or amin < -1.0:
            if amax > amin:
                arr = (arr - amin) / (amax - amin)
            else:
                arr = np.zeros_like(arr)

    return torch.from_numpy(arr).float().unsqueeze(0)  # (1, H, W)


def load_any(path):
    """
    Loads either a .npy array (via load_array) or a standard image file
    (PNG/JPG/etc, via PIL), returning a (1, H, W) float32 tensor in a
    consistent format either way. Used by infer.py so it works regardless
    of whether the actual test set ships as .npy (matching NoisyLR) or
    as image files.
    """
    path_str = str(path)
    if path_str.endswith(".npy"):
        return load_array(path_str)
    from PIL import Image
    img = Image.open(path_str).convert("L")
    arr = np.array(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)