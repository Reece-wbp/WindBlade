import argparse
import math
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from typing import List, Tuple

import cv2
import faiss
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import timm
import torch
import torch.nn.functional as F
import torchvision.transforms as T


device = "cuda" if torch.cuda.is_available() else "cpu"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(root: str) -> List[str]:
    paths: List[str] = []
    for dn, _, fnames in os.walk(root):
        for f in sorted(fnames):
            if os.path.splitext(f)[1].lower() in IMG_EXTS:
                paths.append(os.path.join(dn, f))
    return paths


def build_transform(image_size: int) -> T.Compose:
    return T.Compose(
        [
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def load_image(path: str, image_size: int) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    transform = build_transform(image_size)
    return transform(img).unsqueeze(0)


class ViTFeatureExtractor(torch.nn.Module):
    """
    纯预训练 ViT patch 特征提取器。
    直接使用 ImageNet 预训练权重，不做任何微调。
    """

    def __init__(self, model_name: str = "vit_base_patch16_224", img_size: int = 512):
        super().__init__()
        try:
            self.model = timm.create_model(
                model_name,
                pretrained=True,
                img_size=img_size,
                dynamic_img_size=True,
            )
        except TypeError:
            self.model = timm.create_model(model_name, pretrained=True, img_size=img_size)
        self.model.reset_classifier(0)
        self.model.eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.model.forward_features(x)
        patch_tokens = feat[:, 1:, :]
        return F.normalize(patch_tokens, dim=-1, eps=1e-8)

    def patch_size(self) -> int:
        patch = getattr(self.model.patch_embed, "patch_size", 16)
        if isinstance(patch, tuple):
            return int(patch[0])
        return int(patch)


def build_memory_bank(
    model: ViTFeatureExtractor,
    image_paths: List[str],
    image_size: int,
    batch_size: int,
) -> np.ndarray:
    feats: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start : start + batch_size]
            batch = [load_image(path, image_size) for path in batch_paths]
            x = torch.cat(batch, dim=0).to(device)
            patch = model(x)  # [B, N, C]
            patch = patch.cpu().numpy().astype("float32")
            feats.append(patch.reshape(-1, patch.shape[-1]))
    return np.concatenate(feats, axis=0).astype("float32")


def build_faiss_index(memory: np.ndarray) -> faiss.IndexFlatL2:
    index = faiss.IndexFlatL2(memory.shape[1])
    index.add(memory)
    return index


def patch_grid_hw(num_patches: int) -> Tuple[int, int]:
    side = int(math.sqrt(num_patches))
    if side * side != num_patches:
        raise ValueError(f"patch 数量 {num_patches} 不是平方数，无法还原二维网格")
    return side, side


def compute_anomaly_map(
    model: ViTFeatureExtractor,
    index: faiss.IndexFlatL2,
    image_path: str,
    image_size: int,
    k: int,
) -> np.ndarray:
    img = load_image(image_path, image_size).to(device)
    with torch.no_grad():
        patch = model(img).squeeze(0).cpu().numpy().astype("float32")
    D, _ = index.search(patch, k)
    scores = D.mean(axis=1)
    h, w = patch_grid_hw(len(scores))
    amap = scores.reshape(h, w)
    amap = cv2.resize(amap, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    amap = (amap - amap.min()) / (amap.max() - amap.min() + 1e-8)
    return amap


def visualize(image_path: str, anomaly_map: np.ndarray, image_size: int, save_path: str) -> None:
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)
    img = cv2.resize(img, (image_size, image_size))
    heat = cv2.applyColorMap((anomaly_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay = (0.6 * img + 0.4 * heat).astype(np.uint8)

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.title("Original")
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("Anomaly Map")
    plt.imshow(anomaly_map, cmap="jet")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title("Overlay")
    plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="纯预训练 ViT + patch 特征 + kNN 的单脚本异常检测"
    )
    parser.add_argument("--normal_dir", type=str, default="data/normal", help="健康样本目录")
    parser.add_argument("--test", type=str, required=True, help="单张待检测图片路径")
    parser.add_argument(
        "--model_name",
        type=str,
        default="vit_base_patch16_224",
        help="timm 中的预训练 ViT 模型名",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=512,
        help="输入到 ViT 的统一尺寸，默认 512",
    )
    parser.add_argument("--batch_size", type=int, default=8, help="建库时的推理 batch size")
    parser.add_argument("--k", type=int, default=9, help="kNN 邻居个数")
    parser.add_argument(
        "--out",
        type=str,
        default="outputs_knn2/infer_preview.png",
        help="保存可视化结果的路径",
    )
    args = parser.parse_args()

    if args.image_size <= 0:
        raise ValueError("image_size 必须大于 0")
    if args.batch_size <= 0:
        raise ValueError("batch_size 必须大于 0")

    normal_paths = list_images(args.normal_dir)
    if not normal_paths:
        raise RuntimeError(f"{args.normal_dir} 下未找到健康样本图片")

    print(f"设备: {device}")
    print(f"模型: {args.model_name}")
    print(f"输入尺寸: {args.image_size}")
    print(f"健康图数量: {len(normal_paths)}")

    model = ViTFeatureExtractor(model_name=args.model_name, img_size=args.image_size).to(device)
    print(f"patch size: {model.patch_size()}")

    print("构建正常样本 patch 记忆库 ...")
    memory = build_memory_bank(model, normal_paths, args.image_size, args.batch_size)
    print(f"memory bank shape: {memory.shape}")
    index = build_faiss_index(memory)

    print("对测试图执行 patch kNN 分析 ...")
    amap = compute_anomaly_map(model, index, args.test, args.image_size, args.k)
    visualize(args.test, amap, args.image_size, args.out)
    print(f"结果已保存到 {args.out}")


if __name__ == "__main__":
    # 批量处理时关闭 matplotlib 的图形界面后台，防止内存泄漏和卡顿
    import matplotlib

    matplotlib.use('Agg')

    try:
        # ======= 在这里直接写绝对路径和参数 =======
        normal_dir = r"D:\python_project\blade\DATA"  # 正常样本文件夹
        test_dir = r"D:\python_project\blade\TEST"  # 测试图片文件夹
        out_dir = r"D:\python_project\blade\outputs_knn2"  # 批量输出文件夹(建议也用绝对路径)
        model_name, img_size, batch_size, k = "vit_base_patch16_224", 512, 8, 9
        # ===========================================

        if not os.path.exists(normal_dir) or not os.path.exists(test_dir):
            raise FileNotFoundError("找不到指定的 normal 或 test 文件夹，请检查路径！")

        normal_paths = list_images(normal_dir)
        test_paths = list_images(test_dir)
        if not normal_paths: raise ValueError("正常样本目录下没有图片！")
        if not test_paths: raise ValueError("测试目录下没有图片！")

        # 1. 加载模型
        print(f"[{device}] 正在加载 {model_name} ...")
        model = ViTFeatureExtractor(model_name, img_size).to(device)

        # 2. 建库（批量处理时，这一步只需执行一次）
        print(f"正在构建记忆库 ({len(normal_paths)} 张图) ...")
        memory = build_memory_bank(model, normal_paths, img_size, batch_size)
        index = build_faiss_index(memory)

        # 3. 批量推理
        os.makedirs(out_dir, exist_ok=True)  # 确保输出文件夹存在
        print(f"开始批量处理 ({len(test_paths)} 张测试图) ...\n")

        for idx, img_path in enumerate(test_paths):
            # 提取文件名并生成新的保存路径 (例如：test.jpg -> test_result.png)
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            out_path = os.path.join(out_dir, f"{base_name}_result.png")

            print(f"[{idx + 1}/{len(test_paths)}] 正在处理: {base_name}")

            amap = compute_anomaly_map(model, index, img_path, img_size, k)
            visualize(img_path, amap, img_size, out_path)

        print(f"\n全部完成！结果已全部保存至: {out_dir}")

    except Exception as e:
        print(f"\n运行失败: {e}")

    finally:
        input("\n按回车键退出...")  # 防止双击闪退
