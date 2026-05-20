import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import os
from pathlib import Path
import argparse

from models.vectorization_model import EncoderDecoder, ResNetVectorizer, UNetVectorizer
from data.dataset import TifSvgDataset, EdgeDetectionDataset

class Trainer:
    def __init__(self, model, train_loader, val_loader, device, learning_rate=0.001, 
                 weight_decay=1e-5, checkpoint_dir='checkpoints'):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5
        )
        
        self.best_val_loss = float('inf')
        self.history = {'train_loss': [], 'val_loss': []}
    
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(self.train_loader, desc='Training')
        for tif_batch, target_batch, _ in pbar:
            tif_batch = tif_batch.to(self.device)
            target_batch = target_batch.to(self.device)
            
            self.optimizer.zero_grad()
            output = self.model(tif_batch)
            loss = self.criterion(output, target_batch)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.6f}'})
        
        avg_loss = total_loss / len(self.train_loader)
        self.history['train_loss'].append(avg_loss)
        return avg_loss
    
    def validate(self):
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc='Validating')
            for tif_batch, target_batch, _ in pbar:
                tif_batch = tif_batch.to(self.device)
                target_batch = target_batch.to(self.device)
                
                output = self.model(tif_batch)
                loss = self.criterion(output, target_batch)
                total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        self.history['val_loss'].append(avg_loss)
        return avg_loss
    
    def save_checkpoint(self, epoch, filename='checkpoint.pth.tar'):
        checkpoint_path = self.checkpoint_dir / filename
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_loss': self.history['train_loss'],
            'val_loss': self.history['val_loss'],
            'best_val_loss': self.best_val_loss,
        }, checkpoint_path)
        print(f"Checkpoint saved to {checkpoint_path}")
    
    def train(self, num_epochs, resume_from=None):
        start_epoch = 0
        
        if resume_from:
            checkpoint = torch.load(resume_from)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.history = {
                'train_loss': checkpoint['train_loss'],
                'val_loss': checkpoint['val_loss'],
            }
            self.best_val_loss = checkpoint['best_val_loss']
            start_epoch = checkpoint['epoch'] + 1
            print(f"Resumed from epoch {start_epoch}")
        
        for epoch in range(start_epoch, num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            
            train_loss = self.train_epoch()
            val_loss = self.validate()
            
            self.scheduler.step(val_loss)
            
            print(f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
            
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch, 'best_model.pth.tar')
                print(f"✓ New best model saved! Val Loss: {val_loss:.6f}")
            
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(epoch, f'checkpoint_epoch_{epoch+1}.pth.tar')
        
        print("\nTraining completed!")
        return self.history

def download_sample_data():
    print("Downloading sample training data...")
    
    try:
        from torchvision import datasets, transforms
        print("You can use standard datasets or provide your own TIF-SVG pairs")
    except:
        pass
    
    print("Please place your training data in the 'trainData' directory")
    print("Expected format: paired .tif and .svg files with same base name")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train TIF to SVG vectorization model')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=8, help='Batch size')
    parser.add_argument('--img-size', type=int, default=512, help='Input image size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--data-dir', type=str, default='trainData', help='Data directory')
    parser.add_argument('--model', type=str, default='encoder_decoder', 
                       choices=['encoder_decoder', 'resnet', 'unet'], help='Model architecture')
    
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if args.model == 'encoder_decoder':
        model = EncoderDecoder(input_channels=3, output_channels=3).to(device)
    elif args.model == 'unet':
        model = UNetVectorizer(input_channels=3, output_channels=3).to(device)
    else:
        model = ResNetVectorizer(pretrained=True).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    full_dataset = TifSvgDataset(args.data_dir, img_size=args.img_size, augment=True)
    
    if len(full_dataset) == 0:
        print("No training data found! Please add TIF-SVG pairs to the data directory.")
        download_sample_data()
        exit(1)
    
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=args.lr,
        checkpoint_dir='checkpoints'
    )
    
    history = trainer.train(num_epochs=args.epochs, resume_from=args.resume)
    
    print("\nTraining history:")
    print(f"Final Train Loss: {history['train_loss'][-1]:.6f}")
    print(f"Final Val Loss: {history['val_loss'][-1]:.6f}")
    print(f"Best Val Loss: {trainer.best_val_loss:.6f}")
