"""
Inference & Evaluation script to rank top 10 best and worst samples.
"""
import argparse
import os
import glob
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from model import RestorationUNet
from io_utils import load_array

UPSCALE_FACTOR = 2  # 128->256 or 256->512 per problem statement[cite: 1]


def load_model(weights_path, base, device):
    state = torch.load(weights_path, map_location=device, weights_only=False)
    
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
        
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


def restore_image(model, in_path, device):
    arr = load_array(in_path).squeeze(0).numpy()
    h, w = arr.shape
    x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)

    target_h, target_w = h * UPSCALE_FACTOR, w * UPSCALE_FACTOR
    x_up = F.interpolate(x, size=(target_h, target_w), mode="bicubic", align_corners=False)
    x_up = x_up.clamp(-3.0, 4.0).to(device)

    with torch.no_grad():
        out = model(x_up).clamp(0, 1)

    out_arr = out.squeeze().cpu().numpy().astype(np.float32)
    x_up_arr = x_up.squeeze().cpu().numpy().astype(np.float32)
    x_up_arr = np.clip(x_up_arr, 0.0, 1.0)
    
    return x_up_arr, out_arr


def save_three_panel_figure(input_arr, pred_arr, gt_arr, fname, psnr_val, ssim_val, rank_label, save_path):
    """Generates the exact Matplotlib 3-panel plot: [Input | Model Prediction | Ground Truth]"""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    
    # Title matching requested format
    title_text = f"{fname} [{rank_label}]: PSNR={psnr_val:.2f}dB, SSIM={ssim_val:.4f}"
    fig.suptitle(title_text, fontsize=12)

    # Panel 1: Input
    axes[0].imshow(input_arr, cmap='gray')
    axes[0].set_title("Input (noisy LR)", fontsize=10)
    axes[0].axis('off')

    # Panel 2: Model prediction
    axes[1].imshow(pred_arr, cmap='gray')
    axes[1].set_title("Model prediction", fontsize=10)
    axes[1].axis('off')

    # Panel 3: Ground truth
    axes[2].imshow(gt_arr, cmap='gray')
    axes[2].set_title("Ground truth", fontsize=10)
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True, help="Path to NoisyLR folder")
    parser.add_argument("--gt_dir", type=str, required=True, help="Path to GT folder")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to store top/worst plots")
    parser.add_argument("--weights", type=str, default="./checkpoints/best_model.pt")
    parser.add_argument("--base", type=int, default=64)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    model = load_model(args.weights, args.base, device)
    
    best_dir = os.path.join(args.output_dir, "top_10_best")
    worst_dir = os.path.join(args.output_dir, "top_10_worst")
    os.makedirs(best_dir, exist_ok=True)
    os.makedirs(worst_dir, exist_ok=True)

    input_files = sorted(glob.glob(os.path.join(args.input_dir, "*.npy")))
    if not input_files:
        raise RuntimeError(f"No .npy files found in {args.input_dir}")

    print(f"Evaluating {len(input_files)} total images...")
    results = []

    for i, in_path in enumerate(input_files, 1):
        fname = os.path.basename(in_path)
        gt_path = os.path.join(args.gt_dir, fname)

        if not os.path.exists(gt_path):
            continue

        # Run inference and load ground truth
        input_arr, pred_arr = restore_image(model, in_path, device)
        gt_arr = load_array(gt_path).squeeze(0).numpy().astype(np.float32)
        gt_arr = np.clip(gt_arr, 0.0, 1.0)

        # Calculate PSNR & SSIM
        data_range = 1.0
        p_val = psnr(gt_arr, pred_arr, data_range=data_range)
        s_val = ssim(gt_arr, pred_arr, data_range=data_range)

        results.append({
            'fname': fname,
            'input_arr': input_arr,
            'pred_arr': pred_arr,
            'gt_arr': gt_arr,
            'psnr': p_val,
            'ssim': s_val
        })

        if i % 100 == 0 or i == len(input_files):
            print(f"Processed [{i}/{len(input_files)}] images...")

    # Sort results by PSNR score
    results = sorted(results, key=lambda x: x['psnr'], reverse=True)

    # Overall summary statistics -- needed for the results slide (mean/std
    # across the whole eval set), not just the best/worst extremes below.
    all_psnr = np.array([r['psnr'] for r in results])
    all_ssim = np.array([r['ssim'] for r in results])
    summary = (
        f"Evaluated {len(results)} images\n"
        f"PSNR: mean={all_psnr.mean():.2f}dB  std={all_psnr.std():.2f}  "
        f"min={all_psnr.min():.2f}  max={all_psnr.max():.2f}\n"
        f"SSIM: mean={all_ssim.mean():.4f}  std={all_ssim.std():.4f}  "
        f"min={all_ssim.min():.4f}  max={all_ssim.max():.4f}"
    )
    print("\n" + summary)
    with open(os.path.join(args.output_dir, "summary_metrics.txt"), "w") as f:
        f.write(summary + "\n")

    # Save Top 10 Best Cases
    print("\nSaving Top 10 Best Cases...")
    for idx, item in enumerate(results[:10], 1):
        save_path = os.path.join(best_dir, f"best_{idx:02d}_{item['fname'].replace('.npy', '.png')}")
        save_three_panel_figure(
            item['input_arr'], item['pred_arr'], item['gt_arr'],
            item['fname'], item['psnr'], item['ssim'],
            f"BEST #{idx}", save_path
        )

    # Save Top 10 Worst Cases
    print("Saving Top 10 Worst Cases...")
    for idx, item in enumerate(results[-10:], 1):
        save_path = os.path.join(worst_dir, f"worst_{idx:02d}_{item['fname'].replace('.npy', '.png')}")
        save_three_panel_figure(
            item['input_arr'], item['pred_arr'], item['gt_arr'],
            item['fname'], item['psnr'], item['ssim'],
            f"WORST #{idx}", save_path
        )

    print(f"\nEvaluation complete! Saved 20 total plots to {args.output_dir}")


if __name__ == "__main__":
    main()