import argparse
import os
import torch
from torchvision import transforms
from PIL import Image
from pathlib import Path

from model import ResUNet

def parse_args():
    parser = argparse.ArgumentParser(description='Inference Script for KLA Restoration')
    parser.add_argument('--model_path', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--input_dir', type=str, default='./data/val/input', help='Directory with input images')
    parser.add_argument('--output_dir', type=str, default='./results', help='Directory to save outputs')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Device to use')
    parser.add_argument('--in_channels', type=int, default=1, help='Number of input channels')
    parser.add_argument('--out_channels', type=int, default=1, help='Number of output channels')
    parser.add_argument('--scale_factor', type=int, default=1, help='Upscale factor if SR task')
    return parser.parse_args()

def main():
    args = parse_args()
    device = torch.device(args.device)
    
    # Load Model
    model = ResUNet(n_channels=args.in_channels, n_classes=args.out_channels).to(device)
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    os.makedirs(args.output_dir, exist_ok=True)
    input_path = Path(args.input_dir)
    
    if not input_path.exists():
        print(f"Input directory {input_path} does not exist.")
        return
        
    transform = transforms.ToTensor()
    to_pil = transforms.ToPILImage()
    
    valid_extensions = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.npy')
    image_files = [f for f in input_path.iterdir() if f.suffix.lower() in valid_extensions]
    
    print(f"Found {len(image_files)} images for inference.")
    
    with torch.no_grad():
        for img_file in image_files:
            if img_file.suffix.lower() == '.npy':
                import numpy as np
                input_arr = np.load(img_file)
                input_tensor = torch.from_numpy(input_arr).float()
                if input_tensor.ndim == 2:
                    input_tensor = input_tensor.unsqueeze(0)
                elif input_tensor.ndim == 3 and input_tensor.shape[-1] <= 4:
                    input_tensor = input_tensor.permute(2, 0, 1)
                input_tensor = input_tensor.unsqueeze(0).to(device)
            else:
                img = Image.open(img_file).convert('RGB')
                input_tensor = transform(img).unsqueeze(0).to(device)
            
            import torch.nn.functional as F
            if args.scale_factor > 1:
                input_tensor = F.interpolate(input_tensor, scale_factor=args.scale_factor, mode='bilinear', align_corners=False)
            
            output_tensor = model(input_tensor)
            
            # Post-process: clamp to [0,1]
            output_tensor = torch.clamp(output_tensor.squeeze(0), 0.0, 1.0)
            save_path = os.path.join(args.output_dir, img_file.name)
            
            if img_file.suffix.lower() == '.npy':
                import numpy as np
                out_arr = output_tensor.cpu().numpy()
                if out_arr.shape[0] == 1:
                    out_arr = out_arr[0] # Convert to 2D [H, W]
                np.save(save_path, out_arr)
            else:
                output_img = to_pil(output_tensor.cpu())
                output_img.save(save_path)
            print(f"Saved {save_path}")

if __name__ == '__main__':
    main()
