import argparse
import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import RestorationDataset
from model import ResUNet
from losses import RestorationLoss

def parse_args():
    parser = argparse.ArgumentParser(description='Train KLA Image Restoration Model')
    parser.add_argument('--data_dir', type=str, default='./data', help='Dataset directory')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--preset', type=str, choices=['local', 'cloud'], default='local', help='Training preset')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Device to use')
    parser.add_argument('--in_channels', type=int, default=1, help='Number of input channels')
    parser.add_argument('--out_channels', type=int, default=1, help='Number of output channels')
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Adjust settings based on preset
    if args.preset == 'local':
        print("Using local preset: Small batch, fewer epochs for debugging")
        args.batch_size = 2
        args.epochs = 2
        num_workers = 0
    else:
        print("Using cloud preset: Full training settings")
        num_workers = 4
        
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Model, Loss, Optimizer
    model = ResUNet(n_channels=args.in_channels, n_classes=args.out_channels).to(device)
    criterion = RestorationLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Dataset and DataLoader
    train_dataset = RestorationDataset(args.data_dir)
    
    # Handle empty dataset gracefully for setup phase
    if len(train_dataset) == 0:
        print(f"No training data found in {args.data_dir}. Please add data.")
        return
        
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=num_workers)
    
    os.makedirs('checkpoints', exist_ok=True)
    
    # Training Loop
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for inputs, targets in pbar:
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            import torch.nn.functional as F
            # Dynamically handle resolution mismatch (Super-Resolution)
            if inputs.shape[-2:] != targets.shape[-2:]:
                inputs = F.interpolate(inputs, size=targets.shape[-2:], mode='bilinear', align_corners=False)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            
            loss, loss_dict = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}", 
                              'charb': f"{loss_dict['charb']:.4f}", 
                              'ssim': f"{loss_dict['ssim']:.4f}"})
                              
        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch+1} completed. Average Loss: {avg_loss:.4f}")
        
        # Save checkpoint
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
        }, f"checkpoints/model_epoch_{epoch+1}.pth")

if __name__ == '__main__':
    main()
