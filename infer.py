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
the upscale factor from each input image's own dimensions -- it does NOT
rely on filenames -- so it works regardless of naming convention.
If KLA's actual test images use a different scale factor, change UPSCALE_FACTOR
below (single constant, one place to edit).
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

IMG_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
UPSCALE_FACTOR = 2  # 128->256 or 256->512, per problem statement


def load_model(weights_path, base, device):
    model = RestorationUNet(in_ch=1, base=base)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def restore_image(model, img_path, device):
    img = Image.open(img_path).convert("L")
    w, h = img.size
    arr = np.array(img, dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)

    target_h, target_w = h * UPSCALE_FACTOR, w * UPSCALE_FACTOR
    x_up = F.interpolate(x, size=(target_h, target_w), mode="bicubic", align_corners=False)
    x_up = x_up.clamp(0, 1).to(device)

    with torch.no_grad():
        out = model(x_up).clamp(0, 1)

    out_np = (out.squeeze().cpu().numpy() * 255.0).round().astype(np.uint8)
    return out_np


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
    for ext in IMG_EXTENSIONS:
        input_files.extend(glob.glob(os.path.join(args.input_dir, f"*{ext}")))
    input_files = sorted(input_files)

    if not input_files:
        raise RuntimeError(f"No images found in {args.input_dir}")

    print(f"Found {len(input_files)} images. Running inference...")
    total_time = 0.0

    for i, path in enumerate(input_files, 1):
        fname = os.path.basename(path)
        t0 = time.time()
        restored = restore_image(model, path, device)
        dt = time.time() - t0
        total_time += dt

        out_path = os.path.join(args.output_dir, fname)
        Image.fromarray(restored).save(out_path)
        print(f"  [{i}/{len(input_files)}] {fname} -> {out_path} ({dt*1000:.1f} ms)")

    avg_ms = (total_time / len(input_files)) * 1000
    print(f"\nDone. Average inference time: {avg_ms:.1f} ms/image")
    print(f"Outputs written to: {args.output_dir}")


if __name__ == "__main__":
    main()