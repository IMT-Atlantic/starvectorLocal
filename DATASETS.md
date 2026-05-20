# 公开数据集汇总 - TIF/SVG 矢量化训练

## 🎯 推荐数据集

### 1. VFIG-Data (⭐⭐⭐⭐⭐ 最推荐)

**基本信息**
- **规模**: 66,000+ 图像-SVG 配对
- **来源**: https://huggingface.co/datasets/QijiaHe/VFIG-Data
- **论文**: VFig: Vectorizing Complex Figures in SVG with Vision-Language Models (2026)

**特点**
- ✅ 专门为**图表矢量化**设计（与你的需求完美匹配！）
- ✅ 包含科学论文图表、复杂图表、简单图表
- ✅ 高质量筛选
- ✅ 提供栅格图像和对应的 SVG 文件
- ✅ 非常适合深度学习训练

**数据集组成**
1. VFig-Data-Complex-Diagrams: 真实科学论文图表
2. VFig-Data-Simple-Diagrams: 简单学术图表
3. VFig-Data-Procedural: 程序生成的图表

**如何下载**
```bash
python download_datasets.py
# 选择 1
```

或手动：
```python
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="QijiaHe/VFIG-Data",
    repo_type="dataset",
    local_dir="datasets/vfig_data"
)
```

---

### 2. MMSVG-Icon

**基本信息**
- **规模**: 约 100 万 SVG 图标
- **来源**: https://huggingface.co/OmniSVG/MMSVG-Icon
- **论文**: OmniSVG: An Open-Source Project for SVG Generation from Text and Images

**特点**
- ✅ 大量图标数据
- ✅ 涵盖多种图标风格
- ✅ 适合学习基本图形到矢量的转换

**适用场景**
- 图标类图像的矢量化
- 简单几何图形的识别
- 作为辅助训练数据

---

### 3. MMSVG-Illustration

**基本信息**
- **规模**: 大量插画和复杂图形
- **来源**: https://huggingface.co/OmniSVG/MMSVG-Illustration

**特点**
- ✅ 复杂插画
- ✅ 涵盖多种艺术风格
- ✅ 比图标更复杂

**适用场景**
- 复杂插画的矢量化
- 提高模型对复杂图形的处理能力

---

### 4. SVG-Stack (StarVector)

**基本信息**
- **规模**: 2.1M SVG 样本
- **来源**: https://github.com/StarVector/StarVector
- **论文**: StarVector: Generating Scalable Vector Graphics Code from Images and Text (CVPR 2025)

**特点**
- ✅ 超大规模数据集
- ✅ 多样化的 SVG 类型
- ✅ 适合大规模预训练
- ⚠️ 下载较大

**包含内容**
- 训练集: 2.1M 样本
- 验证集: 108K 样本
- 测试集: 5.7K 样本

---

### 5. HeisenVec

**基本信息**
- **规模**: 2.2M SVG 图像
- **来源**: vHector and HeisenVec 论文 (NeurIPS 2025)
- **特点**: SVG 与文本描述配对

**用途**
- 文本到 SVG 生成
- 多模态学习

---

## 📊 数据集对比

| 数据集 | 规模 | 类型 | 难度 | 推荐度 | 适合你的需求 |
|--------|------|------|------|--------|-------------|
| **VFIG-Data** | 66K | 图表 | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ✅ 完美匹配 |
| MMSVG-Icon | 1M | 图标 | ⭐⭐ | ⭐⭐⭐⭐ | 辅助训练 |
| MMSVG-Illustration | 较大 | 插画 | ⭐⭐⭐⭐ | ⭐⭐⭐ | 扩展能力 |
| SVG-Stack | 2.1M | 混合 | ⭐⭐⭐ | ⭐⭐⭐ | 大规模预训练 |

---

## 🚀 快速开始

### 步骤 1: 下载 VFIG-Data (推荐)

```bash
conda activate plot
python download_datasets.py
```

### 步骤 2: 检查数据格式

下载后，数据集通常包含：
```
datasets/vfig_data/
├── images/           # 栅格图像 (PNG/JPEG)
├── svgs/            # SVG 文件
└── metadata.json    # 元数据
```

### 步骤 3: 调整数据格式

VFIG-Data 可能需要格式调整，创建适配脚本：

```python
# prepare_vfig_data.py
from pathlib import Path
import shutil
import json

def prepare_vfig_for_training(data_dir, output_dir):
    """将 VFIG-Data 转换为训练格式"""
    data_path = Path(data_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 假设图像在 images/ 目录，SVG 在 svgs/ 目录
    images_dir = data_path / "images"
    svgs_dir = data_path / "svgs"

    if not images_dir.exists() or not svgs_dir.exists():
        print("检查数据目录结构...")
        print(f"可用目录: {list(data_path.iterdir())}")
        return

    # 创建符号链接或复制
    for img_file in images_dir.glob("*.png"):
        svg_file = svgs_dir / f"{img_file.stem}.svg"
        if svg_file.exists():
            # 创建配对
            target_img = output_path / img_file.name
            target_svg = output_path / svg_file.name
            if not target_img.exists():
                shutil.copy(img_file, target_img)
            if not target_svg.exists():
                shutil.copy(svg_file, target_svg)

    print(f"准备完成！数据保存在: {output_path}")

if __name__ == "__main__":
    prepare_vfig_for_training(
        data_dir="datasets/vfig_data",
        output_dir="trainData"
    )
```

### 步骤 4: 开始训练

```bash
# 使用 VFIG-Data 训练
python train.py --data-dir trainData --epochs 100 --batch-size 8
```

---

## 💡 使用建议

### 方案 1: 仅使用 VFIG-Data (推荐新手)
```bash
# 专注学习图表类图像
python train.py --data-dir trainData --epochs 200
```
**优点**: 数据集质量高，与你的需求匹配
**缺点**: 数据量相对较小

### 方案 2: 混合多个数据集
```bash
# 合并多个数据集提高泛化能力
python train.py --data-dir combined_data --epochs 200
```
**优点**: 泛化能力更强
**缺点**: 需要额外的数据处理

### 方案 3: 两阶段训练
1. 第一阶段: 使用大规模通用数据预训练
2. 第二阶段: 使用 VFIG-Data 微调

---

## ⚠️ 注意事项

### 数据版权
- 检查每个数据集的许可证
- VFIG-Data: 学术使用，可能需要遵循特定协议
- MMSVG: 查看具体许可证

### 数据质量
- 建议先小规模测试
- 检查 SVG 的质量（是否有损坏）
- 验证图像-SVG 配对是否正确

### 硬件要求
- SVG-Stack (2.1M): 需要大量存储空间 (~50GB+)
- VFIG-Data (66K): 适中 (~5-10GB)
- MMSVG-Icon (1M): 较大 (~20GB+)

---

## 📥 下载地址汇总

| 数据集 | 下载链接 |
|--------|---------|
| VFIG-Data | https://huggingface.co/datasets/QijiaHe/VFIG-Data |
| MMSVG-Icon | https://huggingface.co/OmniSVG/MMSVG-Icon |
| MMSVG-Illustration | https://huggingface.co/OmniSVG/MMSVG-Illustration |
| SVG-Stack | https://github.com/StarVector/StarVector |
| HeisenVec | 联系作者获取 |

---

## 🎓 下一步

1. **下载数据集**: `python download_datasets.py`
2. **准备数据**: 根据实际情况调整数据格式
3. **小规模测试**: 先用少量数据测试流程
4. **完整训练**: 满意后进行完整训练
5. **评估优化**: 根据结果调整策略

---

## 📚 参考资源

- VFIG 论文: https://arxiv.org/pdf/2603.24575
- StarVector 论文: https://cvpr.thecvf.com/document/34902
- OmniSVG 项目: https://github.com/OmniSVG/OmniSVG

如果你有更多问题或需要帮助准备数据，请告诉我！
