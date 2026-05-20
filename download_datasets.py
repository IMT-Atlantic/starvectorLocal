import os
import subprocess
import sys
from pathlib import Path

def install_requirements():
    print("安装必要的依赖...")
    packages = ['huggingface_hub', 'requests']
    for package in packages:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', package])
    print("依赖安装完成！\n")

def download_vfig_dataset():
    print("=" * 60)
    print("下载 VFIG-Data 数据集 (66K 图像-SVG 配对)")
    print("=" * 60)
    print("来源: https://huggingface.co/datasets/QijiaHe/VFIG-Data")
    print("描述: 专门为图表矢量化设计，包含科学图表和复杂图表")
    print("规模: 66,000+ 图像-SVG 配对")
    print("-" * 60)

    dataset_dir = Path("datasets/vfig_data")
    dataset_dir.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import snapshot_download

        print("\n开始下载 VFIG-Data...")
        print("(这可能需要几分钟到几小时，取决于网络速度)\n")

        snapshot_download(
            repo_id="QijiaHe/VFIG-Data",
            repo_type="dataset",
            local_dir=str(dataset_dir),
            local_dir_use_symlinks=False,
        )

        print(f"\n✓ VFIG-Data 下载完成！保存到: {dataset_dir}")
        return True

    except Exception as e:
        print(f"\n✗ 下载失败: {e}")
        print("\n备选方案：")
        print("1. 手动访问: https://huggingface.co/datasets/QijiaHe/VFIG-Data")
        print("2. 点击 'Files' 标签")
        print("3. 下载所需文件")
        return False

def download_mmsvg_icon():
    print("\n" + "=" * 60)
    print("下载 MMSVG-Icon 数据集 (约 1M SVG 图标)")
    print("=" * 60)
    print("来源: https://huggingface.co/OmniSVG/MMSVG-Icon")
    print("描述: 大量图标和简单图形，适合基础训练")
    print("-" * 60)

    dataset_dir = Path("datasets/mmsvg_icon")
    dataset_dir.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import snapshot_download

        print("\n开始下载 MMSVG-Icon...")
        snapshot_download(
            repo_id="OmniSVG/MMSVG-Icon",
            repo_type="dataset",
            local_dir=str(dataset_dir),
            local_dir_use_symlinks=False,
        )

        print(f"\n✓ MMSVG-Icon 下载完成！保存到: {dataset_dir}")
        return True

    except Exception as e:
        print(f"\n✗ 下载失败: {e}")
        return False

def download_mmsvg_illustration():
    print("\n" + "=" * 60)
    print("下载 MMSVG-Illustration 数据集")
    print("=" * 60)
    print("来源: https://huggingface.co/OmniSVG/MMSVG-Illustration")
    print("描述: 插画和复杂图形")
    print("-" * 60)

    dataset_dir = Path("datasets/mmsvg_illustration")
    dataset_dir.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import snapshot_download

        print("\n开始下载 MMSVG-Illustration...")
        snapshot_download(
            repo_id="OmniSVG/MMSVG-Illustration",
            repo_type="dataset",
            local_dir=str(dataset_dir),
            local_dir_use_symlinks=False,
        )

        print(f"\n✓ MMSVG-Illustration 下载完成！保存到: {dataset_dir}")
        return True

    except Exception as e:
        print(f"\n✗ 下载失败: {e}")
        return False

def download_svg_stack():
    print("\n" + "=" * 60)
    print("下载 SVG-Stack 数据集 (StarVector 训练集)")
    print("=" * 60)
    print("来源: https://github.com/StarVector/StarVector")
    print("描述: 2.1M SVG 样本，用于 StarVector 模型训练")
    print("注意: 需要从 GitHub 仓库获取")
    print("-" * 60)

    print("\n请手动访问以下链接下载：")
    print("https://github.com/StarVector/StarVector")
    print("\n或者使用 git clone:")
    print("git clone https://github.com/StarVector/StarVector.git")

    return False

def check_existing_datasets():
    print("\n" + "=" * 60)
    print("检查现有的数据集")
    print("=" * 60)

    datasets = [
        ("datasets/vfig_data", "VFIG-Data"),
        ("datasets/mmsvg_icon", "MMSVG-Icon"),
        ("datasets/mmsvg_illustration", "MMSVG-Illustration"),
    ]

    for path, name in datasets:
        if Path(path).exists() and any(Path(path).iterdir()):
            print(f"✓ {name}: 已存在于 {path}")
            file_count = len(list(Path(path).rglob("*")))
            print(f"  文件数: {file_count}")
        else:
            print(f"✗ {name}: 未找到")

def main():
    print("\n" + "=" * 60)
    print("TIF 到 SVG 矢量化 - 公开数据集下载工具")
    print("=" * 60)

    install_requirements()
    check_existing_datasets()

    print("\n" + "=" * 60)
    print("可用数据集")
    print("=" * 60)
    print("1. VFIG-Data (推荐)    - 66K 图像-SVG 配对，专门为图表设计")
    print("2. MMSVG-Icon         - 约 1M SVG 图标")
    print("3. MMSVG-Illustration - 插画和复杂图形")
    print("4. SVG-Stack          - 2.1M SVG 样本 (StarVector)")
    print("5. 下载所有推荐数据集")
    print("-" * 60)

    choice = input("请选择要下载的数据集 (1-5，默认1): ").strip() or "1"

    if choice == "1":
        success = download_vfig_dataset()
        if success:
            print("\n建议：先使用 VFIG-Data 训练，如果需要更多数据再下载其他数据集")

    elif choice == "2":
        download_mmsvg_icon()

    elif choice == "3":
        download_mmsvg_illustration()

    elif choice == "4":
        download_svg_stack()

    elif choice == "5":
        print("\n按顺序下载所有推荐数据集...\n")
        vfig_success = download_vfig_dataset()
        if vfig_success:
            proceed = input("\nVFIG-Data 下载成功！是否继续下载 MMSVG-Icon？(y/n): ").strip().lower()
            if proceed == 'y':
                download_mmsvg_icon()
    else:
        print("无效选择")

    print("\n" + "=" * 60)
    print("下载完成后的下一步")
    print("=" * 60)
    print("1. 查看下载的数据: ls -la datasets/")
    print("2. 准备训练数据: 参考 PREPARE_DATA.md")
    print("3. 开始训练: python train.py --data-dir datasets/vfig_data")
    print("=" * 60)

if __name__ == "__main__":
    main()
