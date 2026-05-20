# TIF 到 SVG 矢量化 - 深度学习训练总结

## 硬件配置
- **GPU**: NVIDIA RTX 4090 24GB
- **CUDA**: 12.8
- **虚拟环境**: plot (Python 3.9)
- **PyTorch**: 2.8.0

## 训练数据
- **数据量**: 6 对 TIF-SVG 样本
- **数据位置**: `trainData/`
- **图像尺寸**: 256x256
- **批次大小**: 2
- **数据增强**: 翻转、旋转

## 模型架构

### 1. Encoder-Decoder (6.1M 参数)
- 4 层编码 + 3 层解码
- 批归一化 + ReLU
- 适合快速训练和测试

### 2. UNet (31M 参数) ⭐ 推荐
- 跳跃连接结构
- 更好的细节保留
- 适合图像到图像转换

### 3. ResNet-34 (预训练)
- ImageNet 预训练权重
- 强大的特征提取
- 适合小样本学习

## 训练配置

```bash
python train.py --epochs 300 --batch-size 2 --img-size 256 --model unet
```

**参数说明**:
- `--epochs 300`: 训练 300 轮
- `--batch-size 2`: 批次大小 2
- `--img-size 256`: 输入图像 256x256
- `--model unet`: 使用 UNet 架构
- `--lr 0.001`: 学习率 0.001（默认）

## 训练进度

### Epoch 1
- Train Loss: 0.2381
- Val Loss: 0.2287 ✓ Best

### Epoch 2
- Train Loss: 0.2281
- Val Loss: 0.2294

### Epoch 3
- 训练中...

## 预期训练时间
- **总轮数**: 300 epochs
- **每轮时间**: ~40 秒（2 个训练 batch + 1 个验证 batch）
- **预计总时间**: ~3.3 小时

## 检查点
- `checkpoints/best_model.pth.tar`: 验证集最佳模型
- `checkpoints/checkpoint_epoch_X.pth.tar`: 每 10 轮保存一次

## 使用训练好的模型

```bash
# 批量转换
python inference.py --model checkpoints/best_model.pth.tar \
                    --input trainData \
                    --output output_vectorized \
                    --model-type unet

# 查看训练历史
python visualize_history.py
```

## 性能提升建议

### 1. 增加训练数据
- 收集更多 TIF-SVG 配对
- 使用数据合成
- 目标：50+ 样本

### 2. 调整超参数
```bash
# 更小的学习率，更多轮数
python train.py --lr 0.0001 --epochs 500

# 更大的图像尺寸
python train.py --img-size 512
```

### 3. 数据增强
- 随机缩放
- 颜色抖动
- 弹性变形

### 4. 迁移学习
- 在更大相关数据集上预训练
- 然后 fine-tune

## 评估指标
- **MSE Loss**: 均方误差
- **视觉质量**: 人工检查
- **结构完整性**: 边缘连续性
- **可编辑性**: SVG 元素分离度

## 下一步计划
1. ✅ 完成当前训练（300 epochs）
2. ⏳ 评估模型质量
3. ⏳ 进行实际转换测试
4. ⏳ 收集更多训练数据
5. ⏳ 优化模型性能

## 常见问题

**Q: 训练 Loss 不下降？**
- 检查学习率是否合适
- 增加训练轮数
- 检查数据质量

**Q: 验证 Loss 波动大？**
- 数据量太少，正常现象
- 增加数据增强
- 使用更小的学习率

**Q: 显存不足？**
- 减小 batch size
- 减小 image size
- 使用更小的模型

## 联系
如有问题请查看 README.md 或联系开发者。
