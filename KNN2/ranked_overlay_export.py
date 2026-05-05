from __future__ import annotations

"""
按 KNN_V2 的异常分数对测试图排序，导出叠加图（与 KNN_V2.visualize 第三联一致：0.6 原图 + 0.4 JET）。

在下方「仅改本节」填写路径后直接运行本文件：
  python ranked_overlay_export.py

文件名：rank_{排名}_score_{异常值}.png（分数降序，rank0001 为最高异常分）
"""

import importlib.util
import os
import sys
from pathlib import Path

import cv2
import numpy as np

_BLADE_ROOT = Path(__file__).resolve().parent.parent


def _load_knn_v2():
    """同目录下的 KNN_V2.py 作为模块加载（避免包名大小写问题）。"""
    here = Path(__file__).resolve().parent
    path = here / "KNN_V2.py"
    if not path.is_file():
        raise FileNotFoundError(f"未找到 {path}")
    spec = importlib.util.spec_from_file_location("knn_v2_module", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("无法加载 KNN_V2.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _build_memory_bank_with_progress(
    kv,
    model,
    image_paths: list[str],
    image_size: int,
    batch_size: int,
) -> np.ndarray:
    """与 KNN_V2.build_memory_bank 相同逻辑，但每批打印进度（原实现无输出，大图集像卡死）。"""
    feats: list[np.ndarray] = []
    n = len(image_paths)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_paths = image_paths[start:end]
            batch = [kv.load_image(path, image_size) for path in batch_paths]
            x = torch.cat(batch, dim=0).to(kv.device)
            patch = model(x)
            patch = patch.cpu().numpy().astype("float32")
            feats.append(patch.reshape(-1, patch.shape[-1]))
            print(f"  记忆库进度: {end}/{n} 张", flush=True)
    return np.concatenate(feats, axis=0).astype("float32")


def save_overlay_bgr(
    image_path: str,
    anomaly_map_01: np.ndarray,
    image_size: int,
    save_path: str | Path,
) -> None:
    """anomaly_map_01: 与 compute_anomaly_map 返回的可视化热力一致，约 [0,1]。"""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)
    img = cv2.resize(img, (image_size, image_size))
    g = np.clip(anomaly_map_01.astype(np.float32), 0.0, 1.0)
    heat = cv2.applyColorMap((g * 255.0 + 0.5).astype(np.uint8), cv2.COLORMAP_JET)
    overlay = (0.6 * img.astype(np.float32) + 0.4 * heat.astype(np.float32)).astype(np.uint8)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), overlay)


def run(
    *,
    normal_dir: str,
    test_dir: str,
    out_dir: str,
    model_name: str = "vit_base_patch16_224",
    img_size: int = 512,
    batch_size: int = 8,
    k: int = 9,
) -> None:
    kv = _load_knn_v2()
    device = kv.device

    if not os.path.isdir(normal_dir):
        raise SystemExit(f"找不到 normal_dir: {normal_dir}")
    if not os.path.isdir(test_dir):
        raise SystemExit(f"找不到 test_dir: {test_dir}")

    normal_paths = kv.list_images(normal_dir)
    test_paths = kv.list_images(test_dir)
    if not normal_paths:
        raise SystemExit("正常样本目录下没有图片")
    if not test_paths:
        raise SystemExit("测试目录下没有图片")

    print(f"[{device}] 加载 {model_name} …")
    model = kv.ViTFeatureExtractor(model_name, img_size).to(device)
    print(
        f"构建记忆库 ({len(normal_paths)} 张，batch={batch_size}) …\n"
        f"  （ViT 逐批提 patch 特征，无进度时这里会很久，属正常；首次下载权重会更慢）",
        flush=True,
    )
    memory = _build_memory_bank_with_progress(kv, model, normal_paths, img_size, batch_size)
    print(f"  记忆库向量形状: {memory.shape}，正在建立 Faiss 索引 …", flush=True)
    index = kv.build_faiss_index(memory)
    print("  Faiss 索引就绪。", flush=True)

    records: list[tuple[str, float, np.ndarray]] = []
    for p in test_paths:
        amap, raw_score = kv.compute_anomaly_map(model, index, p, img_size, k)
        records.append((p, float(raw_score), amap))

    records.sort(key=lambda x: (-x[1], x[0]))

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    for rank, (img_path, score, amap) in enumerate(records, start=1):
        name = f"rank_{rank:04d}_score_{score:.6f}.png"
        dst = out_root / name
        save_overlay_bgr(img_path, amap, img_size, dst)
        print(f"[{rank:04d}/{len(records)}] {name}  <=  {img_path}")

    print(f"完成，共 {len(records)} 张，输出目录: {out_root.resolve()}")


if __name__ == "__main__":
    # ====================== 【仅改本节：路径写死在代码里】 ======================
    normal_dir = str(_BLADE_ROOT / "DATA")  # 仅正常样本，建记忆库（请改成你的路径）
    test_dir = str(_BLADE_ROOT / "TEST")  # 待测图目录（请改成你的路径）
    # 输出目录：固定为 blade 项目下新建文件夹（自动创建）
    out_dir = str(_BLADE_ROOT / "ranked_overlays_knn")
    model_name = "vit_base_patch16_224"
    img_size = 512
    batch_size = 8
    k = 9
    # ==============================================================================

    run(
        normal_dir=normal_dir,
        test_dir=test_dir,
        out_dir=out_dir,
        model_name=model_name,
        img_size=img_size,
        batch_size=batch_size,
        k=k,
    )
