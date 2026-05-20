#!/usr/bin/env python3
"""
StarVector 测试脚本 - 使用预训练模型进行图像转SVG
"""
import torch
from PIL import Image
import os

print("正在加载 StarVector 1B 模型...")

model_name = "starvector/starvector-1b-im2svg"

from transformers import AutoModelForCausalLM, AutoProcessor

starvector = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    trust_remote_code=True
)

processor = starvector.model.processor
tokenizer = starvector.model.svg_transformer.tokenizer

starvector.cuda()
starvector.eval()

print(f"模型已加载到 GPU")
print(f"GPU 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

def image_to_svg(image_path, output_svg_path, max_length=2000):
    """将图像转换为SVG"""
    print(f"处理图像: {image_path}")

    image_pil = Image.open(image_path).convert('RGB')

    image = processor(image_pil, return_tensors="pt")['pixel_values'].cuda()
    if not image.shape[0] == 1:
        image = image.squeeze(0)
    batch = {"Image": image}

    print("正在生成 SVG...")
    with torch.no_grad():
        raw_svg = starvector.generate_im2svg(batch, max_length=max_length)[0]

    from starvector.data.util import process_and_rasterize_svg
    svg_code, raster_image = process_and_rasterize_svg(raw_svg)

    with open(output_svg_path, 'w') as f:
        f.write(svg_code)

    print(f"SVG 已保存到: {output_svg_path}")
    return svg_code, raster_image

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("用法: python test_starvector.py <输入图像> <输出SVG路径> [max_length]")
        print("示例: python test_starvector.py input.png output.svg 2000")
        sys.exit(1)

    input_image = sys.argv[1]
    output_svg = sys.argv[2]
    max_length = int(sys.argv[3]) if len(sys.argv) > 3 else 2000

    svg_code, raster = image_to_svg(input_image, output_svg, max_length)
    print(f"\n生成的 SVG 代码长度: {len(svg_code)} 字符")
    print("\nSVG 预览 (前500字符):")
    print(svg_code[:500] + "..." if len(svg_code) > 500 else svg_code)
