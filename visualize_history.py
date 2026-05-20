import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import json
from pathlib import Path

def plot_training_history(checkpoint_dir='checkpoints'):
    checkpoint_path = Path(checkpoint_dir) / 'best_model.pth.tar'
    
    if not checkpoint_path.exists():
        print(f"No checkpoint found at {checkpoint_path}")
        return
    
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    
    train_loss = checkpoint.get('train_loss', [])
    val_loss = checkpoint.get('val_loss', [])
    
    if len(train_loss) == 0 and len(val_loss) == 0:
        print("No training history found in checkpoint")
        return
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    if len(train_loss) > 0:
        ax1.plot(range(1, len(train_loss)+1), train_loss, 'b-', label='Train Loss', linewidth=2)
    if len(val_loss) > 0:
        ax1.plot(range(1, len(val_loss)+1), val_loss, 'r-', label='Val Loss', linewidth=2)
    
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training and Validation Loss', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    if len(val_loss) > 0:
        best_epoch = np.argmin(val_loss) + 1
        best_val_loss = min(val_loss)
        ax2.bar(['Best Val Loss'], [best_val_loss], color='green', alpha=0.7)
        ax2.set_ylabel('Loss', fontsize=12)
        ax2.set_title(f'Best Model (Epoch {best_epoch})', fontsize=14)
        ax2.text(0, best_val_loss, f'{best_val_loss:.6f}', ha='center', va='bottom', fontsize=12)
        ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    output_path = checkpoint_path.parent / 'training_history.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Training history saved to {output_path}")
    plt.show()

if __name__ == "__main__":
    plot_training_history()
