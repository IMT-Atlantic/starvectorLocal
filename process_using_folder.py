#!/usr/bin/env python3
"""
使用 StarVector 模型处理 Using 文件夹中的 TIF 图片
"""
import torch
from PIL import Image
import os
import glob

print("=" * 60)
print("StarVector - TIF 转 SVG 批量处理")
print("=" * 60)

model_path = "/home/yangpeida/program/imageProcess/tif2svg/starvector_model"
input_dir = "Using"
output_dir = "Using_output"

print(f"模型路径: {model_path}")
print(f"输入目录: {input_dir}")
print(f"输出目录: {output_dir}")

import transformers
from transformers import PreTrainedModel

original_check = PreTrainedModel._check_and_enable_flash_attn_2
def patched_check(cls, *args, **kwargs):
    return
PreTrainedModel._check_and_enable_flash_attn_2 = patched_check

from transformers import AutoModelForCausalLM, AutoProcessor

print("\n正在加载模型...")
starvector = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    trust_remote_code=True,
    attn_implementation="eager"
)

processor = starvector.model.processor
tokenizer = starvector.model.svg_transformer.tokenizer

starvector.cuda()
starvector.eval()

print(f"✓ 模型已加载到 GPU")

def image_to_svg(image_path, output_svg_path, max_length=10000):
    """将图像转换为SVG"""
    print(f"  处理: {os.path.basename(image_path)}")

    image_pil = Image.open(image_path).convert('RGB')
    
    image = processor(image_pil, return_tensors="pt")['pixel_values'].cuda()
    if not image.shape[0] == 1:
        image = image.squeeze(0)
    batch = {"image": image}

    with torch.no_grad():
        raw_svg = starvector.generate_im2svg(batch, max_length=max_length)[0]

    from starvector.data.util import process_and_rasterize_svg
    svg_code, raster_image = process_and_rasterize_svg(raw_svg)

    with open(output_svg_path, 'w') as f:
        f.write(svg_code)

    print(f"    ✓ SVG 已保存 ({len(svg_code)} 字符)")
    return svg_code, raster_image

if __name__ == "__main__":
    os.makedirs(output_dir, exist_ok=True)
    
    tif_files = glob.glob(os.path.join(input_dir, "*.tif")) + glob.glob(os.path.join(input_dir, "*.tiff"))
    png_files = glob.glob(os.path.join(input_dir, "*.png"))
    
    all_files = tif_files + png_files
    
    if not all_files:
        print(f"\n错误: 在 {input_dir} 目录中未找到图片文件")
        exit(1)
    
    print(f"\n找到 {len(all_files)} 个图片文件")
    print("\n开始处理...\n")
    
    success_count = 0
    for i, image_path in enumerate(all_files, 1):
        basename = os.path.splitext(os.path.basename(image_path))[0]
        output_svg_path = os.path.join(output_dir, f"{basename}_starvector.svg")
        
        try:
            svg_code, raster = image_to_svg(image_path, output_svg_path, max_length=10000)
            success_count += 1
        except Exception as e:
            print(f"    ✗ 处理失败: {e}")
    
    print("\n" + "=" * 60)
    print(f"处理完成! 成功: {success_count}/{len(all_files)}")
    print("=" * 60)
