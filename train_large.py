"""
TIF to SVG 矢量化 - 大规模训练脚本
专为 RTX 4090 + 32线程 + 192GB RAM 优化
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
import os
from pathlib import Path
import argparse
import time

from models.vectorization_model import EncoderDecoder, ResNetVectorizer, UNetVectorizer
from data.dataset import TifSvgDataset
from data.vfig_dataset import create_vfig_dataloader

class Trainer:
    def __init__(self, model, train_loader, val_loader, device, 
                 learning_rate=0.001, weight_decay=1e-5, 
                 checkpoint_dir='checkpoints', use_amp=True):
        """
        Args:
            model: 训练模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            device: 训练设备
            learning_rate: 学习率
            weight_decay: 权重衰减
            checkpoint_dir: 检查点保存目录
            use_amp: 是否使用混合精度训练
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.use_amp = use_amp
        
        # 损失函数
        self.criterion = nn.MSELoss()
        
        # 优化器（使用 AdamW）
        self.optimizer = optim.AdamW(
            model.parameters(), 
            lr=learning_rate, 
            weight_decay=weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        # 学习率调度器（余弦退火）
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, 
            T_max=100,
            eta_min=1e-6
        )
        
        # 混合精度训练
        self.scaler = GradScaler(enabled=use_amp)
        
        # 最佳验证损失
        self.best_val_loss = float('inf')
        self.history = {'train_loss': [], 'val_loss': [], 'train_time': [], 'val_time': []}
        
        # TensorBoard 日志
        self.writer = SummaryWriter(log_dir='runs')
        
        # 早停参数
        self.early_stopping_patience = 10
        self.early_stopping_min_delta = 1e-6
        self.early_stopping_counter = 0
        
        # GPU 预热
        self._warmup_gpu()
    
    def _warmup_gpu(self):
        """GPU 预热，避免初始批次慢"""
        print("GPU 预热中...")
        dummy_input = torch.randn(2, 3, 512, 512).to(self.device)
        for _ in range(3):
            with autocast(enabled=self.use_amp):
                _ = self.model(dummy_input)
        print("GPU 预热完成")
    
    def train_epoch(self, epoch):
        """训练一个 epoch"""
        self.model.train()
        total_loss = 0.0
        start_time = time.time()
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1} - Training')
        
        for batch_idx, (img_batch, target_batch, _) in enumerate(pbar):
            img_batch = img_batch.to(self.device, non_blocking=True)
            target_batch = target_batch.to(self.device, non_blocking=True)
            
            self.optimizer.zero_grad(set_to_none=True)
            
            with autocast(enabled=self.use_amp):
                output = self.model(img_batch)
                loss = self.criterion(output, target_batch)
            
            # 反向传播（混合精度）
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            # 累积损失（保持在 GPU 上）
            total_loss += loss.detach()
            
            # 更新进度条
            if batch_idx % 10 == 0:
                pbar.set_postfix({
                    'loss': f'{loss.item():.6f}',
                    'lr': f'{self.optimizer.param_groups[0]["lr"]:.6e}'
                })
        
        avg_loss = (total_loss / len(self.train_loader)).item()
        epoch_time = time.time() - start_time
        
        self.history['train_loss'].append(avg_loss)
        self.history['train_time'].append(epoch_time)
        
        # 记录到 TensorBoard
        self.writer.add_scalar('Loss/train', avg_loss, epoch)
        self.writer.add_scalar('Time/train', epoch_time, epoch)
        self.writer.add_scalar('LearningRate', self.optimizer.param_groups[0]['lr'], epoch)
        
        return avg_loss, epoch_time
    
    def validate(self, epoch):
        """验证一个 epoch"""
        self.model.eval()
        total_loss = 0.0
        start_time = time.time()
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f'Epoch {epoch+1} - Validating')
            for img_batch, target_batch, _ in pbar:
                img_batch = img_batch.to(self.device, non_blocking=True)
                target_batch = target_batch.to(self.device, non_blocking=True)
                
                with autocast(enabled=self.use_amp):
                    output = self.model(img_batch)
                    loss = self.criterion(output, target_batch)
                
                total_loss += loss.detach()
        
        avg_loss = (total_loss / len(self.val_loader)).item()
        epoch_time = time.time() - start_time
        
        self.history['val_loss'].append(avg_loss)
        self.history['val_time'].append(epoch_time)
        
        # 记录到 TensorBoard
        self.writer.add_scalar('Loss/val', avg_loss, epoch)
        self.writer.add_scalar('Time/val', epoch_time, epoch)
        
        return avg_loss, epoch_time
    
    def save_checkpoint(self, epoch, filename='checkpoint.pth.tar'):
        """保存检查点"""
        checkpoint_path = self.checkpoint_dir / filename
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scaler_state_dict': self.scaler.state_dict() if self.use_amp else None,
            'train_loss': self.history['train_loss'],
            'val_loss': self.history['val_loss'],
            'best_val_loss': self.best_val_loss,
        }, checkpoint_path)
        
        # 保留最近5个检查点
        checkpoints = sorted(self.checkpoint_dir.glob('checkpoint_epoch_*.pth.tar'))
        if len(checkpoints) > 5:
            for old_checkpoint in checkpoints[:-5]:
                old_checkpoint.unlink()
    
    def train(self, num_epochs, resume_from=None):
        """主训练循环"""
        start_epoch = 0
        
        # 加载检查点（如果需要）
        if resume_from:
            checkpoint = torch.load(resume_from, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if self.use_amp and 'scaler_state_dict' in checkpoint:
                self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
            self.history = {
                'train_loss': checkpoint['train_loss'],
                'val_loss': checkpoint['val_loss'],
                'train_time': [],
                'val_time': []
            }
            self.best_val_loss = checkpoint['best_val_loss']
            start_epoch = checkpoint['epoch'] + 1
            print(f"从 epoch {start_epoch} 恢复训练")
        
        print(f"\n{'='*60}")
        print(f"开始训练: {num_epochs} epochs")
        print(f"设备: {self.device}")
        print(f"模型参数: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"训练样本: {len(self.train_loader.dataset)}")
        print(f"验证样本: {len(self.val_loader.dataset)}")
        print(f"批次大小: {self.train_loader.batch_size}")
        print(f"混合精度: {'开启' if self.use_amp else '关闭'}")
        print(f"{'='*60}\n")
        
        for epoch in range(start_epoch, num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            
            # 训练
            train_loss, train_time = self.train_epoch(epoch)
            
            # 验证
            val_loss, val_time = self.validate(epoch)
            
            # 更新学习率
            self.scheduler.step()
            
            # 打印统计
            print(f"训练损失: {train_loss:.6f} | 训练时间: {train_time:.2f}s")
            print(f"验证损失: {val_loss:.6f} | 验证时间: {val_time:.2f}s")
            print(f"当前学习率: {self.optimizer.param_groups[0]['lr']:.6e}")
            
            # 保存最佳模型
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch, 'best_model.pth.tar')
                print(f"✓ 新最佳模型保存！验证损失: {val_loss:.6f}")
                # 重置早停计数器
                self.early_stopping_counter = 0
            else:
                # 检查早停条件
                if epoch > 5:  # 至少训练5个epoch后才考虑早停
                    loss_diff = self.best_val_loss - val_loss
                    if loss_diff < self.early_stopping_min_delta:
                        self.early_stopping_counter += 1
                        print(f"早停计数器: {self.early_stopping_counter}/{self.early_stopping_patience}")
                        if self.early_stopping_counter >= self.early_stopping_patience:
                            print(f"\n⚠️ 早停触发！验证损失连续 {self.early_stopping_patience} 轮未改善")
                            print(f"训练提前终止，最佳验证损失: {self.best_val_loss:.6f}")
                            self.writer.close()
                            return self.history
            
            # 每10个epoch保存检查点
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(epoch, f'checkpoint_epoch_{epoch+1}.pth.tar')
            
            # 打印 GPU 利用率
            if self.device.type == 'cuda':
                memory_used = torch.cuda.memory_allocated() / 1024**3
                memory_cached = torch.cuda.memory_reserved() / 1024**3
                print(f"GPU 内存使用: {memory_used:.2f}GB / {memory_cached:.2f}GB")
        
        # 关闭 TensorBoard
        self.writer.close()
        
        print("\n训练完成！")
        print(f"最佳验证损失: {self.best_val_loss:.6f}")
        
        return self.history

def main():
    parser = argparse.ArgumentParser(description='TIF to SVG 矢量化 - 大规模训练')
    
    # 数据配置
    parser.add_argument('--use-vfig', action='store_true', 
                       help='使用 VFIG-Data 数据集')
    parser.add_argument('--vfig-dir', type=str, 
                       default='/home/yangpeida/program/imageProcess/tif2svg/VFIG-Data',
                       help='VFIG-Data 目录')
    parser.add_argument('--data-dir', type=str, default='trainData',
                       help='本地数据目录')
    
    # 训练配置
    parser.add_argument('--epochs', type=int, default=100,
                       help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='批次大小 (RTX 4090 建议: 32-64)')
    parser.add_argument('--img-size', type=int, default=512,
                       help='图像尺寸')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='学习率')
    parser.add_argument('--weight-decay', type=float, default=1e-5,
                       help='权重衰减')
    
    # 模型配置
    parser.add_argument('--model', type=str, default='unet',
                       choices=['encoder_decoder', 'resnet', 'unet'],
                       help='模型架构')
    
    # 硬件配置
    parser.add_argument('--num-workers', type=int, default=16,
                       help='数据加载器线程数 (建议: CPU线程数/2)')
    parser.add_argument('--no-amp', action='store_true',
                       help='禁用混合精度训练')
    
    # 其他配置
    parser.add_argument('--resume', type=str, default=None,
                       help='从检查点恢复训练')
    parser.add_argument('--max-samples', type=int, default=None,
                       help='最大样本数（调试用）')
    
    args = parser.parse_args()
    
    # 设备配置（自动选择 GPU）
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 模型选择
    print(f"选择模型: {args.model}")
    if args.model == 'encoder_decoder':
        model = EncoderDecoder(input_channels=3, output_channels=3).to(device)
    elif args.model == 'unet':
        model = UNetVectorizer(input_channels=3, output_channels=3).to(device)
    else:
        model = ResNetVectorizer(pretrained=True).to(device)
    
    print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")
    
    # 数据加载器
    if args.use_vfig:
        print(f"使用 VFIG-Data: {args.vfig_dir}")
        train_loader, full_dataset = create_vfig_dataloader(
            vfig_dir=args.vfig_dir,
            img_size=args.img_size,
            batch_size=args.batch_size,
            augment=True,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=True
        )
        
        # 分割验证集
        val_size = int(0.1 * len(full_dataset))
        train_size = len(full_dataset) - val_size
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=True
        )
    else:
        print(f"使用本地数据: {args.data_dir}")
        full_dataset = TifSvgDataset(args.data_dir, img_size=args.img_size, augment=True)
        
        train_size = int(0.8 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=True
        )
    
    # 创建训练器
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        use_amp=not args.no_amp
    )
    
    # 开始训练
    history = trainer.train(num_epochs=args.epochs, resume_from=args.resume)
    
    # 打印最终结果
    print("\n" + "="*60)
    print("训练结果")
    print("="*60)
    print(f"最终训练损失: {history['train_loss'][-1]:.6f}")
    print(f"最终验证损失: {history['val_loss'][-1]:.6f}")
    print(f"最佳验证损失: {trainer.best_val_loss:.6f}")
    print(f"总训练时间: {sum(history['train_time']):.2f}s")
    print(f"总验证时间: {sum(history['val_time']):.2f}s")
    print("="*60)

if __name__ == "__main__":
    main()
