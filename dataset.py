import os
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class RestorationDataset(Dataset):
    def __init__(self, data_dir, split=None, transform=None):
        """
        Supports both (NoisyLR, GT) and (input, target) subfolder layouts.
        """
        self.data_dir = Path(data_dir)
        
        # If a split is provided and exists as a subdirectory, append it
        if split and (self.data_dir / split).exists():
            self.data_dir = self.data_dir / split

        # Auto-detect folder names for inputs and targets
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
            print(f"Warning: Could not find matching input/target directories in {self.data_dir}.")
            self.image_files = []
        else:
            valid_extensions = ('.png', '.jpg', '.jpeg')
            self.image_files = sorted([
                f.name for f in self.input_dir.iterdir() 
                if f.suffix.lower() in valid_extensions
            ])
            
            # Verify matching target pairs exist
            valid_pairs = []
            for f in self.image_files:
                if (self.target_dir / f).exists():
                    valid_pairs.append(f)
                else:
                    print(f"Warning: Target image missing for {f}")
            self.image_files = valid_pairs
            print(f"Successfully loaded {len(self.image_files)} paired images from {self.data_dir}")

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        
        input_path = self.input_dir / img_name
        target_path = self.target_dir / img_name
        
        input_img = Image.open(input_path).convert('RGB')
        target_img = Image.open(target_path).convert('RGB')
        
        if self.transform:
            input_img = self.transform(input_img)
            target_img = self.transform(target_img)
            
        return input_img, target_img