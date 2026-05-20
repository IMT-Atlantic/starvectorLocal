# TIF to SVG 矢量化训练文档

## 📋 文档信息

| 项目 | 内容 |
|------|------|
| **项目名称** | TIF to SVG 矢量化 |
| **训练版本** | V1.0 |
| **创建日期** | 2026年5月15日 |
| **最后更新** | 2026年5月15日 |
| **作者** | Auto-generated |

---

## 🎯 训练目标

### 任务描述
将栅格图像（TIF）转换为矢量图形（SVG），通过边缘检测实现图像矢量化，以便对每个元素进行编辑。

### 技术路线
```
输入图像 → 深度学习模型 → 边缘检测图 → SVG路径提取 → SVG输出
```

---

## 📊 数据集信息

### 数据集来源

| 数据集 | 规模 | 来源 | 用途 |
|--------|------|------|------|
| **VFIG-Data** | 66,579 样本 | HuggingFace | 主要训练数据 |
| **本地数据** | 6 样本 | 用户提供 | 测试和验证 |

### VFIG-Data 组成

```
VFIG-Data/
├── VFIG-Data-Complex-Diagrams/    # 60,034 个复杂图表（学术论文图表）
└── VFIG-Data-Shapes-and-Arrows/  # 6,545 个简单图形和箭头
```

### 数据预处理流程

1. **SVG 渲染**: 使用 cairosvg 将 SVG 转换为 512x512 PNG 图像
2. **边缘检测**: 使用 Canny 算子生成边缘图作为训练目标
3. **数据增强**: 随机翻转、旋转（0°/90°/180°/270°）
4. **归一化**: 像素值归一化到 [0, 1]

---

## 🧠 模型架构

### 模型选择

| 模型 | 参数数量 | 特点 | 适用场景 |
|------|---------|------|---------|
| **UNet** | 31M | 编码器-解码器架构，跳跃连接 | **推荐用于矢量化** |
| EncoderDecoder | 12M | 简单编码器-解码器 | 轻量级任务 |
| ResNetVectorizer | 23M | ResNet-34 基础 | 迁移学习 |

### UNet 架构详解

```
输入 (3, 512, 512)
    ↓
┌─────────────────────────────────────────────────────┐
│  Encoder (下采样)                                   │
│  ├── enc1: Conv → BN → ReLU → Conv → BN → ReLU     │
│  ├── enc2: (MaxPool) → Conv → BN → ReLU → ...      │
│  ├── enc3: (MaxPool) → Conv → BN → ReLU → ...      │
│  └── enc4: (MaxPool) → Conv → BN → ReLU → ...      │
└─────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────┐
│  Bottleneck (1024 channels)                         │
└─────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────┐
│  Decoder (上采样 + 跳跃连接)                        │
│  ├── dec4: UpConv → Concat(enc4) → Conv → ...      │
│  ├── dec3: UpConv → Concat(enc3) → Conv → ...      │
│  ├── dec2: UpConv → Concat(enc2) → Conv → ...      │
│  └── dec1: UpConv → Concat(enc1) → Conv → ...      │
└─────────────────────────────────────────────────────┘
    ↓
输出 (3, 512, 512) [Sigmoid]
```

---

## ⚙️ 训练配置

### 当前配置

| 参数 | 值 | 说明 |
|------|-----|------|
| **模型** | UNet | 编码器-解码器架构 |
| **批次大小** | 16 | RTX 4090 24GB 显存限制 |
| **图像尺寸** | 512x512 | 标准高清尺寸 |
| **训练轮数** | 100 | 大规模数据足够收敛 |
| **学习率** | 1e-3 | AdamW 优化器 |
| **权重衰减** | 1e-5 | 正则化 |
| **学习率调度** | Cosine Annealing | T_max=100 |
| **损失函数** | MSE Loss | 回归任务标准损失 |
| **混合精度** | 开启 | 提升训练速度 |
| **数据线程** | 16 | CPU 32线程的一半 |

### 训练环境

| 硬件/软件 | 规格 |
|----------|------|
| **GPU** | NVIDIA RTX 4090 (24GB) |
| **CPU** | 32 线程 |
| **RAM** | 192GB |
| **框架** | PyTorch 2.8.0 |
| **CUDA** | 12.8 |
| **虚拟环境** | plot |

### 启动命令

```bash
# 标准训练命令
source /home/yangpeida/miniconda3/etc/profile.d/conda.sh && \
conda activate plot && \
python train_large.py \
    --use-vfig \
    --vfig-dir "/home/yangpeida/program/imageProcess/tif2svg/VFIG-Data" \
    --model unet \
    --img-size 512 \
    --batch-size 16 \
    --epochs 100 \
    --lr 0.001 \
    --num-workers 16 \
    2>&1 | tee logs/training_unet_bs16_512x512.log
```

### 配置文件位置

| 文件 | 路径 | 说明 |
|------|------|------|
| 训练脚本 | `train_large.py` | 主训练入口 |
| 数据集加载器 | `data/vfig_dataset.py` | VFIG-Data 专用 |
| 模型定义 | `models/vectorization_model.py` | UNet/EncoderDecoder |
| 检查点 | `checkpoints/best_model.pth.tar` | 最佳模型权重 |
| 日志 | `logs/training_unet_bs16_512x512.log` | 训练日志 |

---

## 📈 训练监控

### 关键指标

| 指标 | 监控方式 | 预期范围 |
|------|---------|---------|
| **训练损失** | TensorBoard / 日志 | 持续下降 |
| **验证损失** | TensorBoard / 日志 | 与训练损失接近 |
| **GPU 利用率** | nvidia-smi | 90-100% |
| **显存使用** | nvidia-smi | < 22GB |
| **训练速度** | 日志 | > 3 iterations/秒 |

### 日志分析

```bash
# 实时查看训练进度
tail -f logs/training_unet_bs16_512x512.log

# 查看 GPU 使用情况
nvidia-smi -l 1  # 每秒刷新一次

# 启动 TensorBoard
tensorboard --logdir runs/
```

### 训练状态判断

| 状态 | 表现 | 处理方式 |
|------|------|---------|
| **正常** | Loss 持续下降，验证损失稳定 | 继续训练 |
| **过拟合** | 训练损失下降，验证损失上升 | 增加正则化，提前停止 |
| **欠拟合** | 训练损失和验证损失都很高 | 增加模型容量，延长训练 |
| **OOM** | CUDA out of memory | 减小批次大小或图像尺寸 |

---

## 🧪 验证与评估

### 评估指标

| 指标 | 计算方式 | 说明 |
|------|---------|------|
| **MSE Loss** | 均方误差 | 像素级回归损失 |
| **PSNR** | 峰值信噪比 | 图像质量评估 |
| **SSIM** | 结构相似性 | 结构相似程度 |
| **视觉检查** | 人工评估 | 定性判断效果 |

### 评估流程

```bash
# 快速测试单张图像
python quick_test.py \
    --input test.tif \
    --model checkpoints/best_model.pth.tar \
    --model-type unet

# 批量转换测试
python inference.py \
    --model checkpoints/best_model.pth.tar \
    --input testData \
    --output results
```

### 模型选择策略

1. **最佳模型**: 选择验证损失最低的模型
2. **早停策略**: 若验证损失连续 10 轮不下降，提前停止训练
3. **模型集成**: 可考虑使用多个 epoch 的模型进行集成

---

## 🔧 维护与优化

### 常见问题处理

| 问题 | 原因 | 解决方案 |
|------|------|---------|
| **OOM 错误** | 批次过大或图像尺寸过大 | 减小 batch_size 或 img_size |
| **训练速度慢** | 数据加载瓶颈 | 增加 num_workers，使用 persistent_workers |
| **过拟合** | 数据量不足或模型过大 | 增加数据增强，添加 Dropout，使用正则化 |
| **Loss 震荡** | 学习率过高 | 降低学习率，使用学习率调度 |
| **SVG 渲染失败** | cairosvg 版本问题 | 确保安装最新版本 |

### 优化建议

#### 短期优化
- ✅ 增加数据增强（随机裁剪、颜色抖动）
- ✅ 调整学习率调度策略
- ✅ 添加早停机制

#### 中期优化
- ✅ 尝试更大的模型（如 UNet++）
- ✅ 使用迁移学习预训练
- ✅ 尝试不同的损失函数（如 SSIM Loss）

#### 长期优化
- ✅ 收集更多领域特定数据
- ✅ 尝试端到端 SVG 生成（直接输出 SVG 代码）
- ✅ 集成更先进的矢量化算法

### 模型更新流程

```
1. 评估当前模型性能
2. 分析瓶颈（数据/模型/训练策略）
3. 制定优化方案
4. 修改代码并测试
5. 重新训练并验证
6. 更新文档和配置
```

---

## 📁 项目结构

```
tif2svg/
├── checkpoints/              # 模型检查点
│   └── best_model.pth.tar    # 最佳模型
├── data/                     # 数据相关
│   ├── __init__.py
│   ├── dataset.py            # 本地数据集加载器
│   └── vfig_dataset.py       # VFIG-Data 加载器
├── logs/                     # 训练日志
├── models/                   # 模型定义
│   ├── __init__.py
│   └── vectorization_model.py  # UNet/EncoderDecoder/ResNet
├── runs/                     # TensorBoard 日志
├── train_large.py            # 大规模训练脚本
├── train.py                  # 基础训练脚本
├── inference.py              # 批量推理脚本
├── quick_test.py             # 快速测试脚本
├── tif2svg_converter.py      # 传统方法转换器
├── config.json               # 配置文件
└── README.md                 # 项目说明
```

---

## 📝 训练记录

### 当前训练状态

| 项目 | 信息 |
|------|------|
| **状态** | 训练中 |
| **进度** | Epoch 1/100 |
| **当前 Loss** | ~0.0065 |
| **预计完成时间** | ~33 小时 |
| **日志文件** | `logs/training_unet_bs16_512x512.log` |

### 历史训练记录

| 日期 | 配置 | 结果 |
|------|------|------|
| 2026-05-15 | 6样本, batch=2, epochs=300 | 过拟合，验证损失上升 |
| 2026-05-15 | VFIG-Data, batch=16, epochs=100 | 训练中 |

---

## 📚 参考资源

| 资源 | 链接 |
|------|------|
| VFIG-Data | https://huggingface.co/datasets/QijiaHe/VFIG-Data |
| UNet 论文 | https://arxiv.org/abs/1505.04597 |
| PyTorch 文档 | https://pytorch.org/docs/stable/ |
| cairosvg | https://cairosvg.org/ |

---

## 📮 版本历史

| 版本 | 日期 | 变更说明 |
|------|------|---------|
| V1.0 | 2026-05-15 | 初始版本，基于 VFIG-Data 训练 |

---

**文档维护者**: 自动生成  
**最后更新**: 2026年5月15日  
**状态**: 训练进行中

---

*本文件用于记录和维护 TIF to SVG 矢量化项目的训练配置和过程，便于团队协作和后续优化。*
