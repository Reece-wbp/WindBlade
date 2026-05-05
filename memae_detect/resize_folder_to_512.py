from __future__ import annotations

"""
将目录内图像统一缩放为 512×512（可改 --size），便于与 MemAE 默认输入对齐。

在项目根目录 blade 下执行示例:
  python -m memae_detect.resize_folder_to_512 --in_dir path/to/raw --out_dir path/to/out_512
  python -m memae_detect.resize_folder_to_512 --in_dir path/to/raw --out_dir path/to/out_512 --recursive
"""

import argparse
import os
from pathlib import Path

from PIL import Image

# 与 memae_detect.dataset 中 IMG_EXTS 一致，避免本脚本依赖 torch
_IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def _list_images(root: str, recursive: bool) -> list[str]:
    files: list[str] = []
    if recursive:
        for dirpath, _, fnames in os.walk(root):
            for name in fnames:
                if name.lower().endswith(_IMG_EXTS):
                    files.append(os.path.join(dirpath, name))
    else:
        for name in os.listdir(root):
            p = os.path.join(root, name)
            if os.path.isfile(p) and name.lower().endswith(_IMG_EXTS):
                files.append(p)
    files.sort()
    return files

try:
    _LANCZOS = Image.Resampling.LANCZOS
except AttributeError:
    _LANCZOS = Image.LANCZOS  # Pillow < 9.1


def _save_rgb(img: Image.Image, dest: str, quality: int) -> None:
    ext = Path(dest).suffix.lower()
    if ext in (".jpg", ".jpeg"):
        img.save(dest, quality=quality, optimize=True)
    elif ext == ".webp":
        img.save(dest, quality=quality, method=6)
    else:
        img.save(dest)


def main() -> None:
    ap = argparse.ArgumentParser(description="将文件夹内图片缩放为固定边长（默认 512）。")
    ap.add_argument("--in_dir", type=str, default=r"D:/python_project/blade/resize", help="输入图片目录")
    ap.add_argument("--out_dir", type=str, default=r"D:/python_project/blade/stretched_512", help="输出目录（不会覆盖原目录，除非与 in_dir 相同）")
    ap.add_argument("--recursive", action="store_true", help="递归子目录；输出保持相对路径结构")
    ap.add_argument("--size", type=int, default=512, help="输出正方形边长，默认 512")
    ap.add_argument(
        "--quality",
        type=int,
        default=95,
        help="JPEG/WebP 保存质量（1–95），默认 95",
    )
    args = ap.parse_args()

    in_dir = os.path.abspath(args.in_dir)
    out_root = os.path.abspath(args.out_dir)
    size = max(1, int(args.size))
    quality = max(1, min(95, int(args.quality)))

    if not os.path.isdir(in_dir):
        raise SystemExit(f"输入目录不存在: {in_dir}")

    os.makedirs(out_root, exist_ok=True)

    files = _list_images(in_dir, args.recursive)
    if not files:
        raise SystemExit(f"未找到支持的图片: {in_dir}")

    n_ok = 0
    for src in files:
        rel = os.path.relpath(src, in_dir) if args.recursive else os.path.basename(src)
        dest = os.path.join(out_root, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)

        try:
            with Image.open(src) as im:
                rgb = im.convert("RGB")
                out = rgb.resize((size, size), _LANCZOS)
                _save_rgb(out, dest, quality)
            n_ok += 1
        except OSError as e:
            print(f"跳过（读取/保存失败）: {src}  {e}")

    print(f"完成: {n_ok}/{len(files)} 张 -> {out_root} ({size}×{size})")


if __name__ == "__main__":
    main()
