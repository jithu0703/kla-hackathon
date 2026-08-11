"""
Standalone inference script with side-by-side PNG export option.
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
UPSCALE_FACTOR = 2  # 128->256 or 256->512 per problem statement[cite: 1, 4]


def load_model(weights_path, base, device):
    state = torch.load(weights_path, map_location=device)
    
    # Handle checkpoint dictionary formats[cite: 3]
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
        
    # Auto-detect base channel size from checkpoint weights
    if "enc1.block.0.weight" in state:
        inferred_base = state["enc1.block.0.weight"].shape[0]
        if inferred_base != base:
            print(f"Auto-detected base channels: {inferred_base} (overriding --base {base})")
            base = inferred_base

    model = RestorationUNet(in_ch=1, base=base)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def _load_input(path):
    if str(path).endswith(".npy"):
        arr = load_array(path).squeeze(0).numpy()
        return arr, "npy"
    else:
        img = Image.open(path).convert("L")
        arr = np.array(img, dtype=np.float32) / 255.0
        return arr, "image"


def restore_image(model, in_path, device):
    arr, tag = _load_input(in_path)
    h, w = arr.shape
    x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)

    target_h, target_w = h * UPSCALE_FACTOR, w * UPSCALE_FACTOR
    x_up = F.interpolate(x, size=(target_h, target_w), mode="bicubic", align_corners=False)
    x_up = x_up.clamp(-3.0, 4.0).to(device)

    with torch.no_grad():
        out = model(x_up).clamp(0, 1)

    out_arr = out.squeeze().cpu().numpy().astype(np.float32)
    
    # Upsample input array to match restored output resolution for side-by-side concatenation
    x_up_arr = x_up.squeeze().cpu().numpy().astype(np.float32)
    x_up_arr = np.clip(x_up_arr, 0.0, 1.0)
    
    return x_up_arr, out_arr


def save_side_by_side_png(input_arr, output_arr, save_path):
    """Concatenates input and output horizontally and saves as a single PNG."""
    input_uint8 = (input_arr * 255.0).round().astype(np.uint8)
    output_uint8 = (output_arr * 255.0).round().astype(np.uint8)
    
    # Concatenate side-by-side along width (axis 1)
    side_by_side = np.hstack((input_uint8, output_uint8))
    
    Image.fromarray(side_by_side, mode="L").save(save_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--weights", type=str, default="./checkpoints/best_model.pt")
    parser.add_argument("--base", type=int, default=64)
    parser.add_argument("--num_samples", type=int, default=None, 
                        help="Limit inference to first N images.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    model = load_model(args.weights, args.base, device)
    os.makedirs(args.output_dir, exist_ok=True)

    input_files = []
    for ext in ARRAY_EXTENSIONS + IMG_EXTENSIONS:
        input_files.extend(glob.glob(os.path.join(args.input_dir, f"*{ext}")))
    input_files = sorted(input_files)

    if not input_files:
        raise RuntimeError(f"No files found in {args.input_dir}")

    # Limit to N files if --num_samples is passed
    if args.num_samples is not None:
        input_files = input_files[:args.num_samples]

    print(f"Generating side-by-side PNGs for {len(input_files)} images...")

    for i, path in enumerate(input_files, 1):
        input_arr_up, restored_arr = restore_image(model, path, device)

        # Output format: output_1.png, output_2.png, ...
        out_filename = f"output_{i}.png"
        out_path = os.path.join(args.output_dir, out_filename)
        
        save_side_by_side_png(input_arr_up, restored_arr, out_path)
        print(f"  [{i}/{len(input_files)}] Saved side-by-side: {out_path}")

    print(f"\nCompleted! Outputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()