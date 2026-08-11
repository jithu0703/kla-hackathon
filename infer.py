"""
Standalone inference script.

Per submission requirements:
  - Accepts (a) path to test images directory, (b) path to output directory.
  - Loads the trained model, runs inference on ALL input images, writes
    restored outputs to the output directory.
  - Must run with NO manual edits.

Usage:
  python infer.py --input_dir /path/to/test_images --output_dir /path/to/outputs \
                   --weights ./checkpoints/best_model.pt --base 32

NOTE on target resolution: the model upsamples 2x by design (matches the
128->256 and 256->512 pairs in the problem statement). This script infers
the upscale factor from each input array/image's own dimensions -- it does
NOT rely on filenames -- so it works regardless of naming convention.
If KLA's actual test data uses a different scale factor, change UPSCALE_FACTOR
below (single constant, one place to edit).

Confirmed input format (matches training data): .npy arrays (KLA's
NoisyLR/ folder). PNG/JPG/etc. images are also supported as a fallback in
case the held-out test set is distributed differently.

Output format: written as .npy if the input was .npy, or as PNG if the
input was an image -- so outputs match whatever KLA's eval script expects
to read back.
"""
import argparse
import os
import time
import glob

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from model import RestorationUNet
from io_utils import load_array

IMG_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
ARRAY_EXTENSIONS = (".npy",)
UPSCALE_FACTOR = 2  # 128->256 or 256->512, per problem statement


def load_model(weights_path, base, device):
    model = RestorationUNet(in_ch=1, base=base)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def _load_input(path):
    """
    Returns (array, dtype_tag) where array is float32, shape (H,W), and
    dtype_tag records enough info to save the output back in a matching
    format ("npy_uint8", "npy_uint16", "npy_float", or "image").

    Uses the same normalization rules as training (io_utils.load_array):
    uint8/uint16 are exactly rescaled; float arrays with mild overshoot
    outside [0,1] (the speckle-noise signature) are left UNCLIPPED, since
    the model was trained on that same unclipped signal. Clipping here
    but not during training would create a train/inference mismatch.
    """
    if str(path).endswith(".npy"):
        raw = np.load(path)
        raw = np.squeeze(raw)
        if raw.dtype == np.uint8:
            tag = "npy_uint8"
        elif raw.dtype == np.uint16:
            tag = "npy_uint16"
        else:
            tag = "npy_float"
        arr = load_array(path).squeeze(0).numpy()  # shared logic, no early clipping
        return arr, tag
    else:
        img = Image.open(path).convert("L")
        arr = np.array(img, dtype=np.float32) / 255.0
        return arr, "image"


def _save_output(arr01, out_path, tag):
    """arr01: float32 array in [0,1]. Saves in the format matching the input."""
    if tag == "npy_uint8":
        np.save(out_path, (arr01 * 255.0).round().astype(np.uint8))
    elif tag == "npy_uint16":
        np.save(out_path, (arr01 * 65535.0).round().astype(np.uint16))
    elif tag == "npy_float":
        np.save(out_path, arr01.astype(np.float32))
    else:  # image
        Image.fromarray((arr01 * 255.0).round().astype(np.uint8)).save(out_path)


def restore_image(model, in_path, device):
    arr, tag = _load_input(in_path)
    h, w = arr.shape
    x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)

    target_h, target_w = h * UPSCALE_FACTOR, w * UPSCALE_FACTOR
    # Wide safety bound (not [0,1]) -- matches dataset.py. Preserves the
    # speckle-noise overshoot signal the model was trained on, while
    # guarding against a rare extreme-outlier pixel destabilizing inference.
    x_up = F.interpolate(x, size=(target_h, target_w), mode="bicubic", align_corners=False)
    x_up = x_up.clamp(-3.0, 4.0).to(device)

    with torch.no_grad():
        # Final output IS clamped -- the network's job is done, and both
        # GT and any downstream image save/scoring expect valid [0,1].
        out = model(x_up).clamp(0, 1)

    out_arr = out.squeeze().cpu().numpy().astype(np.float32)
    return out_arr, tag


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--weights", type=str, default="./checkpoints/best_model.pt")
    parser.add_argument("--base", type=int, default=32,
                         help="Must match the base channel count used when the "
                              "weights file was trained (32=local preset, 64=cloud preset).")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if not os.path.isfile(args.weights):
        raise FileNotFoundError(
            f"Weights file not found at {args.weights}. "
            f"Make sure best_model.pt is included in the repository "
            f"and this path is correct."
        )

    model = load_model(args.weights, args.base, device)

    os.makedirs(args.output_dir, exist_ok=True)

    input_files = []
    for ext in ARRAY_EXTENSIONS + IMG_EXTENSIONS:
        input_files.extend(glob.glob(os.path.join(args.input_dir, f"*{ext}")))
    input_files = sorted(input_files)

    if not input_files:
        raise RuntimeError(f"No .npy or image files found in {args.input_dir}")

    print(f"Found {len(input_files)} inputs. Running inference...")
    total_time = 0.0

    for i, path in enumerate(input_files, 1):
        fname = os.path.basename(path)
        t0 = time.time()
        restored_arr, tag = restore_image(model, path, device)
        dt = time.time() - t0
        total_time += dt

        out_path = os.path.join(args.output_dir, fname)
        _save_output(restored_arr, out_path, tag)
        print(f"  [{i}/{len(input_files)}] {fname} -> {out_path} ({dt*1000:.1f} ms)")

    avg_ms = (total_time / len(input_files)) * 1000
    print(f"\nDone. Average inference time: {avg_ms:.1f} ms/image")
    print(f"Outputs written to: {args.output_dir}")


if __name__ == "__main__":
    main()