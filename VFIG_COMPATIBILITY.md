# VFIG-Data 兼容性分析

## 📊 数据格式对比

### 当前代码假设的格式

```
trainData/
├── 3.3-1.tif          # 原始 TIF 图像
├── 3.3-1.svg          # 对应的 SVG 文件
├── 3.3-2.tif
├── 3.3-2.svg
└── ...
```

**特点**：
- ✅ 一对一配对
- ✅ TIF 是原始 raster 图像
- ✅ SVG 是矢量目标
- ✅ 文件名完全匹配（仅扩展名不同）

### VFIG-Data 格式

```
VFIG-Data (HuggingFace Dataset)
├── filename: "arxiv_new__2502.13484v1_window.svg"    # SVG 文件名
├── svg: "<svg xmlns=\"...\">...</svg>"              # SVG 内容字符串
```

**特点**：
- ❌ **没有对应的 raster 图像**（PNG/TIF）
- ❌ 只有 SVG 字符串数据
- ✅ 有 66,579 个 SVG 样本
- ⚠️ 图像尺寸不固定（800x980, 1200x850 等多种）

---

## ⚠️ 关键问题

### 问题 1：缺少原始 raster 图像

**当前任务**：TIF → SVG（边缘检测）
**VFIG-Data**：只有 SVG

**解决方案**：

| 方案 | 描述 | 优点 | 缺点 |
|------|------|------|------|
| **A. SVG 渲染** | 从 SVG 渲染出 PNG，作为输入 | 符合原任务 | SVG → PNG → SVG 有点绕 |
| **B. 边缘图作 Target** | SVG 转边缘图作为目标，SVG 本身也作为输入 | 直接 | 模型可能学到简单映射 |
| **C. 自监督** | SVG 渲染图作为输入和目标 | 最简单 | 失去了"从 TIF 学习"的意义 |

**推荐**：**方案 B** - 使用 SVG 的边缘图作为训练目标

### 问题 2：SVG 渲染性能

- 66,579 个 SVG
- 每次渲染 SVG → PNG 非常慢
- **需要预渲染并缓存**

### 问题 3：图像尺寸不统一

VFIG-Data 的 SVG 有各种尺寸：
```
(960, 980), (1200, 850), (800, 780), (1200, 700), ...
```

**解决方案**：
- 统一 resize 到固定尺寸（如 512x512）
- 保持宽高比，padding

---

## 🔧 需要修改的代码

### 1. 新建 `data/vfig_dataset.py`

```python
"""
VFIG-Data 数据集加载器
将 HuggingFace 的 VFIG-Data 转换为训练格式
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import cv2
from pathlib import Path
import json
from tqdm import tqdm

class VFIGDataset(Dataset):
    """
    VFIG-Data 数据集

    输入：SVG 渲染的 raster 图像
    目标：SVG 的边缘检测图

    这样训练后，模型可以：
    - 输入：任意 raster 图像（TIF）
    - 输出：边缘图
    - 然后从边缘图生成 SVG
    """

    def __init__(self, cache_dir='datasets/vfig_cache', img_size=512, split='train'):
        self.cache_dir = Path(cache_dir)
        self.img_size = img_size
        self.split = split

        # 检查缓存
        self.cache_images = self.cache_dir / 'images'
        self.cache_edges = self.cache_dir / 'edges'

        if not self.cache_images.exists():
            print("首次使用，需要预处理 VFIG-Data...")
            self._prepare_data()
            self._render_svgs()

        # 加载文件列表
        self.image_files = sorted(list(self.cache_images.glob('*.png')))
        print(f"Loaded {len(self.image_files)} samples from {split}")

    def _prepare_data(self):
        """从 HuggingFace 加载 VFIG-Data"""
        from datasets import load_dataset

        print("Loading VFIG-Data from HuggingFace...")

        # 加载复杂图表子集
        ds_complex = load_dataset(
            "QijiaHe/VFIG-Data",
            "VFIG-Data-Complex-Diagrams",
            split="train"
        )

        # 加载简单图表子集
        ds_shapes = load_dataset(
            "QijiaHe/VFIG-Data",
            "VFIG-Data-Shapes-and-Arrows",
            split="train"
        )

        # 合并数据集
        self.dataset = []
        for split_name, ds in [('complex', ds_complex), ('shapes', ds_shapes)]:
            for row in tqdm(ds, desc=f"Processing {split_name}"):
                self.dataset.append({
                    'filename': row['filename'],
                    'svg': row['svg'],
                    'category': split_name
                })

        # 保存为 JSON 方便后续处理
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        with open(self.cache_dir / 'metadata.json', 'w') as f:
            json.dump(self.dataset, f)

        print(f"Total samples: {len(self.dataset)}")

    def _render_svgs(self):
        """将所有 SVG 渲染为 raster 图像和边缘图"""
        import cairosvg

        self.cache_images.mkdir(parents=True, exist_ok=True)
        self.cache_edges.mkdir(parents=True, exist_ok=True)

        # 加载元数据
        if not hasattr(self, 'dataset'):
            with open(self.cache_dir / 'metadata.json', 'r') as f:
                self.dataset = json.load(f)

        for item in tqdm(self.dataset, desc="Rendering SVGs"):
            filename = item['filename'].replace('.svg', '.png')
            svg_content = item['svg']

            try:
                # 渲染 SVG 为 PNG
                png_data = cairosvg.svg2png(
                    bytestring=svg_content.encode('utf-8'),
                    output_width=self.img_size,
                    output_height=self.img_size
                )

                # 保存渲染图像
                img_path = self.cache_images / filename
                with open(img_path, 'wb') as f:
                    f.write(png_data)

                # 生成边缘图
                nparr = np.frombuffer(png_data, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                if img is not None:
                    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
                    edges = cv2.Canny(blurred, 50, 150)
                    edges_color = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)

                    edge_path = self.cache_edges / filename
                    cv2.imwrite(str(edge_path), edges_color)

            except Exception as e:
                print(f"Error rendering {filename}: {e}")
                continue

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        edge_path = self.cache_edges / img_path.name

        # 加载图像
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        edges = cv2.imread(str(edge_path))
        edges = cv2.cvtColor(edges, cv2.COLOR_RGB2BGR)

        # 数据增强
        if np.random.random() > 0.5:
            img = cv2.flip(img, 1).copy()
            edges = cv2.flip(edges, 1).copy()

        if np.random.random() > 0.5:
            img = cv2.flip(img, 0).copy()
            edges = cv2.flip(edges, 0).copy()

        # 转换为 tensor
        img_tensor = torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255.0
        edge_tensor = torch.from_numpy(edges.copy()).permute(2, 0, 1).float() / 255.0

        return img_tensor, edge_tensor, img_path.name
```

### 2. 修改 `train.py`

```python
# 添加 VFIG-Data 支持

import argparse

def main():
    parser.add_argument('--data-dir', type=str, default='trainData',
                       help='Data directory for local data')
    parser.add_argument('--use-vfig', action='store_true',
                       help='Use VFIG-Data from HuggingFace')
    parser.add_argument('--vfig-cache', type=str, default='datasets/vfig_cache',
                       help='Cache directory for VFIG-Data')

    args = parser.parse_args()

    if args.use_vfig:
        from data.vfig_dataset import VFIGDataset
        full_dataset = VFIGDataset(
            cache_dir=args.vfig_cache,
            img_size=args.img_size,
            split='train'
        )
    else:
        from data.dataset import TifSvgDataset
        full_dataset = TifSvgDataset(args.data_dir, img_size=args.img_size, augment=True)

    # ... 后续训练代码不变
```

---

## 📋 修改清单

| 文件 | 修改内容 | 优先级 | 难度 |
|------|---------|--------|------|
| `data/vfig_dataset.py` | 新建 - VFIG-Data 加载器 | ⭐⭐⭐ | ⭐⭐⭐ |
| `train.py` | 添加 `--use-vfig` 参数支持 | ⭐⭐⭐ | ⭐ |
| `dataset.py` | 优化 SVG 渲染缓存机制 | ⭐⭐ | ⭐⭐ |
| `models/__init__.py` | 导出新数据集类 | ⭐ | ⭐ |

---

## 🚀 使用流程

### 步骤 1：首次准备数据（需要 20-30 分钟）

```bash
conda activate plot
python -c "
from data.vfig_dataset import VFIGDataset
ds = VFIGDataset(cache_dir='datasets/vfig_cache', img_size=512)
print(f'Prepared {len(ds)} samples')
"
```

### 步骤 2：使用 VFIG-Data 训练

```bash
python train.py --use-vfig --epochs 100 --batch-size 16
```

### 步骤 3：测试和推理

```bash
# 测试最佳模型
python quick_test.py --input test.tif --model checkpoints/best_model.pth.tar

# 批量转换
python inference.py --model checkpoints/best_model.pth.tar --input testData --output results
```

---

## ⚠️ 注意事项

### 1. 磁盘空间

- VFIG-Data 缓存需要 ~10-20 GB
- 66K 图像 × 512×512×3 ≈ 50 GB（未压缩）
- 建议使用 256×256 可以减少到 ~5 GB

### 2. 首次加载时间

- 从 HuggingFace 下载：10-30 分钟
- SVG 渲染：20-40 分钟
- 后续使用直接从缓存加载

### 3. 训练策略调整

由于数据分布变化：
- **之前**：TIF 真实图像 → SVG 边缘
- **现在**：SVG 渲染图 → SVG 边缘

模型学到的能力：
- 输入：任意图像（TIF、PNG、JPEG）
- 输出：边缘图
- 后续：可以从边缘图生成 SVG

---

## 📊 训练效果预期

| 指标 | 当前（6 样本） | VFIG-Data（66K） | 改善 |
|------|-------------|------------------|------|
| 泛化能力 | 差 | 好 | ⭐⭐⭐⭐⭐ |
| 过拟合 | 严重 | 轻微 | ⭐⭐⭐⭐⭐ |
| 训练时间 | ~3 小时 | ~10 小时 | - |
| 模型质量 | 一般 | 预期好 | ⭐⭐⭐⭐ |

---

## 🎯 建议的下一步行动

1. ✅ **立即**：等待 VFIG-Data 下载完成
2. ✅ **同时**：准备好代码适配
3. ✅ **完成后**：停止当前过拟合的训练
4. ✅ **新训练**：使用 VFIG-Data 重新训练
5. ✅ **评估**：比较新旧模型效果

---

如果你确认要继续，我可以帮你：
1. 创建 `data/vfig_dataset.py`
2. 修改 `train.py` 添加支持
3. 优化缓存机制

需要我现在就实施这些修改吗？
