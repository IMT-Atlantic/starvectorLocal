# StarVector Local Deployment

用于将 TIF 图片转换为可编辑 SVG 矢量图的本地部署方案。

## 📋 环境要求

- Python 3.11+
- PyTorch 2.5+（支持 CUDA）
- NVIDIA GPU（建议 RTX 3090/4090 或更高）
- 至少 24GB GPU 显存

## 🚀 快速开始

### 1. 安装依赖

```bash
# 创建并激活虚拟环境
conda create -n starvector python=3.11
conda activate starvector

# 安装 PyTorch（根据 CUDA 版本调整）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 安装项目依赖
pip install transformers accelerate pillow numpy
pip install -e star-vector/
```

### 2. 准备模型权重

将 StarVector 模型权重放置在以下目录：
```
starvector_model/
├── config.json
├── model-00001-of-00004.safetensors
├── model-00002-of-00004.safetensors
├── model-00003-of-00004.safetensors
├── model-00004-of-00004.safetensors
└── ...
```

### 3. 运行 Smoke Test

```bash
python test_starvector_local.py
```

## 📖 使用方法

### 单张图片转换

```bash
python test_starvector_local.py <输入图片路径> <输出SVG路径> [最大长度]

# 示例
python test_starvector_local.py input.png output.svg 10000
```

### 批量处理文件夹

```bash
python process_using_folder.py
```

该脚本会自动处理 `Using/` 文件夹中的所有图片，并将结果保存到 `Using_output/` 目录。

## 📁 项目结构

```
├── Using/                    # 输入图片目录（TIF/PNG格式）
├── Using_output/             # 输出SVG目录
├── test_output/              # 测试输出目录
├── starvector_model/         # StarVector模型权重
├── star-vector/              # StarVector源码
├── test_starvector_local.py  # 单张图片测试脚本
├── process_using_folder.py   # 批量处理脚本
├── train.py                  # 训练脚本
├── train_large.py            # 大规模训练脚本
└── README.md                 # 本文件
```

## 🛠️ 脚本说明

### test_starvector_local.py
用于测试单张图片的转换效果，支持参数：
- `input_image`: 输入图片路径（默认：star-vector/assets/examples/sample-0.png）
- `output_svg`: 输出SVG路径（默认：test_output/starvector_smoke_test.svg）
- `max_length`: 生成SVG的最大长度（默认：2000）

### process_using_folder.py
批量处理脚本，自动扫描 `Using/` 目录下的所有图片文件：
- 支持 .tif, .tiff, .png 格式
- 输出文件名格式：`{原始文件名}_starvector.svg`

### train.py
训练脚本，用于训练自定义模型：
```bash
python train.py --help
```

## ⚙️ 配置说明

### 模型配置
编辑 `starvector_model/config.json`：
```json
{
  "use_flash_attn": false,
  "torch_dtype": "bfloat16",
  ...
}
```

### 注意事项
1. 首次运行会加载模型到GPU，可能需要几分钟
2. 建议使用 RTX 4090 或更高配置以获得最佳性能
3. 模型权重约 16GB，请确保有足够的磁盘空间

## 📝 输出格式

生成的SVG文件包含：
- 矢量路径（<path>）
- 样式定义（<style>）
- 裁剪路径（<clipPath>）
- 分组图层（<g>）

所有输出SVG均为可编辑格式，支持在 Adobe Illustrator、Inkscape 等软件中进行二次编辑。

## 📄 许可证

本项目基于 StarVector 开源项目，遵循 MIT 许可证。

---

**使用提示**: 如需处理大量图片，请确保有足够的显存和磁盘空间。建议先运行 smoke test 验证环境配置是否正确。
