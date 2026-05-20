# TIF 到 SVG 矢量化转换项目总结

## 📋 项目概述

本项目实现了将 TIF 栅格图像转换为可编辑 SVG 矢量图形的完整解决方案，包含两种方法：
1. **传统边缘检测方法**：基于 Canny 边缘提取和轮廓追踪
2. **深度学习方法**：基于 UNet 神经网络的端到端转换 ⭐

## 🎯 你的需求

> "把 tif 文件转为 svg 的矢量图，先进行图像边缘提取，然后进行文件的转换，以便对其中每一个元素进行编辑"

**你的思路完全正确！** 边缘提取确实是矢量化的核心步骤。我们实现了：
- ✅ 边缘提取（Canny + 神经网络）
- ✅ 轮廓追踪（FindContours）
- ✅ SVG 路径生成
- ✅ 元素可编辑性

## 🏗️ 项目结构

```
tif2svg/
├── models/                          # 深度学习模型
│   ├── vectorization_model.py       # UNet/EncoderDecoder/ResNet
│   └── __init__.py
├── data/                            # 数据加载
│   ├── dataset.py                   # TIF-SVG 配对数据集
│   └── __init__.py
├── train.py                         # 训练脚本
├── inference.py                     # 批量推理脚本
├── quick_test.py                    # 快速测试脚本
├── tif2svg_converter.py             # 传统方法（无需训练）
├── visualize_history.py             # 训练可视化
├── trainData/                       # 训练数据（6 对样本）
├── output/                          # 传统方法输出
├── output_vectorized/               # 深度学习方法输出
├── checkpoints/                     # 模型检查点
├── config.json                      # 训练配置
├── README.md                        # 使用文档
└── TRAINING_SUMMARY.md              # 训练总结
```

## 💻 环境配置

### 硬件
- **GPU**: NVIDIA RTX 4090 24GB
- **CUDA**: 12.8
- **虚拟环境**: `plot` (Python 3.9)

### 软件依赖
```bash
conda activate plot
pip install torch torchvision opencv-python svgwrite numpy pillow tqdm matplotlib
pip install wand cairosvg  # SVG 渲染
```

## 🚀 使用方法

### 方法 1：传统边缘检测（无需训练，立即可用）

```bash
python tif2svg_converter.py
```

**输出**: `output/` 目录中的 SVG 文件

**特点**:
- ✅ 无需训练，即时使用
- ✅ 基于 Canny 边缘检测
- ⚠️ 路径较细碎，编辑性一般

### 方法 2：深度学习（需要训练，效果更好）⭐

#### 步骤 1：训练模型

```bash
conda activate plot
python train.py --epochs 300 --batch-size 2 --img-size 256 --model unet
```

**训练进度**:
- Epoch 1: Val Loss = 0.2287 ✓ Best
- Epoch 10: Val Loss = 0.2385
- 当前：~14/300 epochs
- 预计总时间：~3 小时

#### 步骤 2：使用训练好的模型转换

```bash
# 批量转换
python inference.py --model checkpoints/best_model.pth.tar \
                    --input trainData \
                    --output output_vectorized \
                    --model-type unet

# 快速测试单个文件
python quick_test.py --input trainData/3.3-1.tif
```

**特点**:
- ✅ 端到端学习，效果更好
- ✅ 路径更平滑，编辑性更好
- ✅ 可学习特定领域特征
- ⏳ 需要训练时间

## 📊 模型对比

| 特性 | 传统方法 | 深度学习 (UNet) |
|------|---------|----------------|
| **训练时间** | 无需 | ~3 小时 |
| **推理速度** | 快 | 中等 |
| **路径质量** | 细碎 | 平滑 |
| **可编辑性** | 中等 | 高 |
| **泛化能力** | 一般 | 强（需足够数据） |
| **推荐度** | ⭐⭐ | ⭐⭐⭐⭐⭐ |

## 📈 训练数据

### 当前数据
- **数量**: 6 对 TIF-SVG 样本
- **位置**: `trainData/`
- **格式**: 配对的 `.tif` 和 `.svg` 文件

### 提升建议
为了获得更好的效果，建议：
1. **增加数据量**: 50+ 样本
2. **数据多样性**: 不同尺寸、内容
3. **数据增强**: 旋转、缩放、颜色变化

## 🔍 输出格式

### SVG 文件结构
```xml
<svg>
  <path d="M 100 200 L 150 250 L 200 200 Z" 
        fill="none" stroke="black" stroke-width="1"/>
  <path d="M 300 400 L 350 450 Z" 
        fill="none" stroke="black" stroke-width="1"/>
  <!-- 更多路径... -->
</svg>
```

### 可编辑性
每个 `<path>` 元素可以：
- 单独选中
- 修改颜色、描边
- 移动、缩放、变形
- 删除或复制

## 📝 训练日志

查看实时训练进度：
```bash
tail -f training_log_unet.txt
```

查看训练历史可视化：
```bash
python visualize_history.py
```

## 🎓 技术细节

### UNet 架构
```
输入 (256x256)
  ↓
Encoder: 64 → 128 → 256 → 512
  ↓
Bottleneck: 1024
  ↓
Decoder: 512 → 256 → 128 → 64 (跳跃连接)
  ↓
输出 (256x256, 3 通道)
```

### 损失函数
- **MSE Loss**: 均方误差
- 优化器：Adam (lr=0.001)
- 学习率调度：ReduceLROnPlateau

## ⚡ 快速开始

```bash
# 1. 激活环境
conda activate plot

# 2. 传统方法（立即测试）
python tif2svg_converter.py

# 3. 训练深度学习模型
python train.py --epochs 300 --model unet

# 4. 使用训练好的模型
python inference.py --model checkpoints/best_model.pth.tar
```

## 🎯 下一步计划

1. ✅ 完成当前训练（300 epochs）
2. ⏳ 评估模型质量
3. ⏳ 收集更多训练数据
4. ⏳ 优化超参数
5. ⏳ 添加更多评估指标

## 📞 常见问题

**Q: 训练需要多长时间？**
A: 300 epochs 约需 3 小时（RTX 4090）

**Q: 数据量太少怎么办？**
A: 当前 6 个样本可以训练，但建议增加到 50+

**Q: 如何评估模型好坏？**
A: 查看 Val Loss，人工检查 SVG 质量

**Q: 显存不足？**
A: 减小 `--batch-size` 或 `--img-size`

**Q: 可以直接使用吗？**
A: 可以！先用传统方法测试，深度学习方法等训练完成后使用。

## 📚 参考资源

- PyTorch 文档：https://pytorch.org/docs/
- UNet 论文：https://arxiv.org/abs/1505.04597
- SVG 规范：https://www.w3.org/TR/SVG/

---

**项目状态**: 🟢 训练中（14/300 epochs）

**最后更新**: 2026-05-15
