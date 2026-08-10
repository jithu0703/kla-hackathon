import os
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class RestorationDataset(Dataset):
    def __init__(self, data_dir, split='train', transform=None):
        """
        Auto-discovers paired image paths from a directory.
        Expects structure:
        data_dir/
            train/
                input/
                target/
            val/
                input/
                target/
        """
        self.data_dir = Path(data_dir) / split
        self.input_dir = self.data_dir / 'input'
        self.target_dir = self.data_dir / 'target'
        
        self.transform = transform or transforms.ToTensor()
        
        # Discover images
        if not self.input_dir.exists() or not self.target_dir.exists():
            print(f"Warning: Directory {self.data_dir} does not contain input/target subfolders.")
            self.image_files = []
        else:
            # Assuming matching filenames
            valid_extensions = ('.png', '.jpg', '.jpeg')
            self.image_files = sorted([
                f.name for f in self.input_dir.iterdir() 
                if f.suffix.lower() in valid_extensions
            ])
            
            # Verify pairs exist
            valid_pairs = []
            for f in self.image_files:
                if (self.target_dir / f).exists():
                    valid_pairs.append(f)
                else:
                    print(f"Warning: Target image missing for {f}")
            self.image_files = valid_pairs

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        
        input_path = self.input_dir / img_name
        target_path = self.target_dir / img_name
        
        input_img = Image.open(input_path).convert('RGB')
        target_img = Image.open(target_path).convert('RGB')
        
        if self.transform:
            # Note: For strict paired transforms (e.g. random crop/flip), 
            # you need a custom transform or Albumentations to apply the same transform to both.
            # Here we just apply ToTensor for simplicity.
            input_img = self.transform(input_img)
            target_img = self.transform(target_img)
            
        return input_img, target_img
