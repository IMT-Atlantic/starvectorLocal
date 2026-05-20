#!/usr/bin/env python3
"""
StarVector Smoke Test - 使用本地模型进行图像转SVG
使用 eager attention 实现
"""
import torch
from PIL import Image
import os

print("=" * 60)
print("StarVector Smoke Test (Eager Attention)")
print("=" * 60)

model_path = "/home/yangpeida/program/imageProcess/tif2svg/starvector_model"
print(f"使用本地模型: {model_path}")

import transformers
from transformers import PreTrainedModel

original_check = PreTrainedModel._check_and_enable_flash_attn_2
def patched_check(cls, *args, **kwargs):
    print("  [PATCHED] 跳过 flash_attn 检查")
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
print(f"✓ GPU 显存总量: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

def image_to_svg(image_path, output_svg_path, max_length=2000):
    """将图像转换为SVG"""
    print(f"\n处理图像: {image_path}")

    image_pil = Image.open(image_path).convert('RGB')
    print(f"  图像尺寸: {image_pil.size}")

    image = processor(image_pil, return_tensors="pt")['pixel_values'].cuda()
    if not image.shape[0] == 1:
        image = image.squeeze(0)
    batch = {"image": image}

    print("  正在生成 SVG...")
    with torch.no_grad():
        raw_svg = starvector.generate_im2svg(batch, max_length=max_length)[0]

    from starvector.data.util import process_and_rasterize_svg
    svg_code, raster_image = process_and_rasterize_svg(raw_svg)

    with open(output_svg_path, 'w') as f:
        f.write(svg_code)

    print(f"  ✓ SVG 已保存到: {output_svg_path}")
    return svg_code, raster_image

if __name__ == "__main__":
    import sys

    input_image = "star-vector/assets/examples/sample-0.png"
    output_svg = "test_output/starvector_smoke_test.svg"
    max_length = 2000

    if len(sys.argv) > 1:
        input_image = sys.argv[1]
    if len(sys.argv) > 2:
        output_svg = sys.argv[2]
    if len(sys.argv) > 3:
        max_length = int(sys.argv[3])

    os.makedirs(os.path.dirname(output_svg), exist_ok=True)

    print("\n" + "=" * 60)
    print("开始推理测试")
    print("=" * 60)

    svg_code, raster = image_to_svg(input_image, output_svg, max_length)

    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60)
    print(f"\nSVG 代码长度: {len(svg_code)} 字符")
    print("\nSVG 预览 (前800字符):")
    print("-" * 40)
    print(svg_code[:800] + "..." if len(svg_code) > 800 else svg_code)
    print("-" * 40)
