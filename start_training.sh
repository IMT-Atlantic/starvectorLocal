#!/bin/bash

# ==============================================================================
# TIF to SVG 矢量化训练启动脚本
# 专为 RTX 4090 + 32线程 + 192GB RAM 优化
# ==============================================================================

echo "=============================================="
echo "    TIF to SVG 矢量化训练 - 大规模配置"
echo "=============================================="
echo "GPU: RTX 4090 (24GB VRAM)"
echo "CPU: 32 线程"
echo "RAM: 192GB"
echo "=============================================="

# 激活虚拟环境
echo ""
echo "激活虚拟环境..."
conda activate plot

# 设置环境变量（优化性能）
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export CUDA_LAUNCH_BLOCKING=0
export TORCH_USE_CUDA_DSA=0

# 显示 GPU 信息
echo ""
echo "GPU 信息:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits

# ==============================================
# 训练配置（针对 RTX 4090 优化）
# ==============================================

# 模型选择
MODEL="unet"                  # unet, encoder_decoder, resnet

# 图像尺寸
IMG_SIZE=512                  # 512 或 256（256 可使用更大 batch_size）

# 批次大小（RTX 4090 24GB 建议值）
BATCH_SIZE=32                 # 512x512: 32-64, 256x256: 64-128

# 训练轮数
EPOCHS=100                    # 大规模数据建议 100-200

# 学习率
LEARNING_RATE=0.001

# 数据加载器线程数（CPU线程数的一半）
NUM_WORKERS=16

# ==============================================
# 开始训练
# ==============================================

echo ""
echo "=============================================="
echo "训练配置"
echo "=============================================="
echo "模型: $MODEL"
echo "图像尺寸: ${IMG_SIZE}x${IMG_SIZE}"
echo "批次大小: $BATCH_SIZE"
echo "训练轮数: $EPOCHS"
echo "学习率: $LEARNING_RATE"
echo "数据线程: $NUM_WORKERS"
echo "=============================================="
echo ""

# 创建日志目录
mkdir -p logs

# 开始训练（带日志）
python train_large.py \
    --use-vfig \
    --vfig-dir "/home/yangpeida/program/imageProcess/tif2svg/VFIG-Data" \
    --model $MODEL \
    --img-size $IMG_SIZE \
    --batch-size $BATCH_SIZE \
    --epochs $EPOCHS \
    --lr $LEARNING_RATE \
    --num-workers $NUM_WORKERS \
    2>&1 | tee "logs/training_${MODEL}_bs${BATCH_SIZE}_${IMG_SIZE}x${IMG_SIZE}.log"

echo ""
echo "=============================================="
echo "训练完成！"
echo "日志已保存到: logs/training_${MODEL}_bs${BATCH_SIZE}_${IMG_SIZE}x${IMG_SIZE}.log"
echo "最佳模型: checkpoints/best_model.pth.tar"
echo "=============================================="
