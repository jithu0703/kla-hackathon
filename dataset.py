import os
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class RestorationDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        """
        Loads pairs directly from data_dir/NoisyLR and data_dir/GT
        or data_dir/input and data_dir/target.
        """
        self.data_dir = Path(data_dir)

        # Detect subfolder naming scheme
        if (self.data_dir / 'NoisyLR').exists() and (self.data_dir / 'GT').exists():
            self.input_dir = self.data_dir / 'NoisyLR'
            self.target_dir = self.data_dir / 'GT'
        elif (self.data_dir / 'input').exists() and (self.data_dir / 'target').exists():
            self.input_dir = self.data_dir / 'input'
            self.target_dir = self.data_dir / 'target'
        else:
            self.input_dir = self.data_dir
            self.target_dir = self.data_dir
        
        self.transform = transform or transforms.ToTensor()
        
        # Discover images
        if not self.input_dir.exists() or not self.target_dir.exists():
            print(f"Warning: Directories not found in {self.data_dir}")
            self.image_files = []
        else:
            valid_extensions = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.npy')
            self.image_files = sorted([
                f.name for f in self.input_dir.iterdir() 
                if f.suffix.lower() in valid_extensions
            ])
            
            # Verify target files exist
            valid_pairs = [f for f in self.image_files if (self.target_dir / f).exists()]
            self.image_files = valid_pairs
            print(f"Successfully loaded {len(self.image_files)} paired images from {self.data_dir}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        
        input_path = self.input_dir / img_name
        target_path = self.target_dir / img_name
        
        if input_path.suffix.lower() == '.npy':
            import numpy as np
            import torch
            input_img = np.load(input_path)
            target_img = np.load(target_path)
            
            # Convert to Tensor directly for .npy
            input_img = torch.from_numpy(input_img).float()
            target_img = torch.from_numpy(target_img).float()
            
            # Ensure C, H, W layout
            if input_img.ndim == 2:
                input_img = input_img.unsqueeze(0)
                target_img = target_img.unsqueeze(0)
            elif input_img.ndim == 3 and input_img.shape[-1] <= 4:
                input_img = input_img.permute(2, 0, 1)
                target_img = target_img.permute(2, 0, 1)
                
        else:
            input_img = Image.open(input_path).convert('RGB')
            target_img = Image.open(target_path).convert('RGB')
            
            if self.transform:
                input_img = self.transform(input_img)
                target_img = self.transform(target_img)
            
        return input_img, target_img