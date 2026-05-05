from __future__ import annotations

import os

# 解决国内下载超时和Windows缓存警告
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import math
from typing import List, Optional, Tuple

import cv2
import faiss
import matplotlib

matplotlib.use('Agg')  # 批量处理必须关闭图形界面，防内存泄漏
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import timm
import torch
import torch.nn.functional as F
import torchvision.transforms as T

device = "cuda" if torch.cuda.is_available() else "cpu"
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def list_images(root: str) -> List[str]:
    paths: List[str] = []
    for dn, _, fnames in os.walk(root):
        for f in sorted(fnames):
            if os.path.splitext(f)[1].lower() in IMG_EXTS:
                paths.append(os.path.join(dn, f))
    return paths


def build_transform(image_size: int) -> T.Compose:
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def load_image(path: str, image_size: int) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    transform = build_transform(image_size)
    return transform(img).unsqueeze(0)


class ViTFeatureExtractor(torch.nn.Module):
    def __init__(self, model_name: str = "vit_base_patch16_224", img_size: int = 512):
        super().__init__()
        try:
            self.model = timm.create_model(model_name, pretrained=True, img_size=img_size, dynamic_img_size=True)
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
        return int(patch[0]) if isinstance(patch, tuple) else int(patch)


def build_memory_bank(model: ViTFeatureExtractor, image_paths: List[str], image_size: int,
                      batch_size: int) -> np.ndarray:
    feats: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start: start + batch_size]
            batch = [load_image(path, image_size) for path in batch_paths]
            x = torch.cat(batch, dim=0).to(device)
            patch = model(x)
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
) -> Tuple[np.ndarray, float]:
    """返回: (用于画图的热力图0~1, 用于评估的真实距离分数)"""
    img = load_image(image_path, image_size).to(device)
    with torch.no_grad():
        patch = model(img).squeeze(0).cpu().numpy().astype("float32")
    D, _ = index.search(patch, k)
    scores = D.mean(axis=1)
    h, w = patch_grid_hw(len(scores))

    amap_raw = scores.reshape(h, w)

    # 【关键修复】提取原始分数用于评估 (取top 1%异常区域的均值，比单纯取max更抗噪)
    flat_scores = amap_raw.flatten()
    top_k_num = max(1, int(len(flat_scores) * 0.01))
    image_score = float(np.mean(np.sort(flat_scores)[-top_k_num:]))

    # 单独生成供画图用的归一化热力图
    amap_vis = cv2.resize(amap_raw, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    amap_vis = (amap_vis - amap_vis.min()) / (amap_vis.max() - amap_vis.min() + 1e-8)

    return amap_vis, image_score


def visualize(image_path: str, anomaly_map: np.ndarray, image_size: int, save_path: str) -> None:
    img = cv2.imread(image_path)
    if img is None: raise FileNotFoundError(image_path)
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


def evaluate(y_true: list, y_score: list, threshold: float):
    """根据阈值计算指标"""
    y_pred = [1 if s >= threshold else 0 for s in y_score]
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)

    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    return accuracy, precision, recall, f1, tp, fp, fn, tn


def sweep_thresholds(
    y_true: List[int],
    y_score: List[float],
    *,
    include_midpoints: bool = True,
    n_grid: int = 2001,
) -> Tuple[float, Tuple[float, float, float, float, int, int, int, int]]:
    """在 [0,1] 网格+分数中点上搜索，返回 F1 最优的阈值与指标。"""
    thresholds = _threshold_candidates(
        y_score,
        include_midpoints=include_midpoints,
        n_grid=n_grid,
    )
    best_thr = 0.5
    best = (-1.0, -1.0, -1.0, -1.0, 0, 0, 0, 0)  # acc,prec,rec,f1,tp,fp,fn,tn
    for thr in thresholds:
        acc, prec, rec, f1, tp, fp, fn, tn = evaluate(y_true, y_score, float(thr))
        if f1 > best[3]:
            best_thr = float(thr)
            best = (acc, prec, rec, f1, tp, fp, fn, tn)
    return best_thr, best


def _threshold_candidates(
    y_score: List[float],
    *,
    include_midpoints: bool = True,
    n_grid: int = 2001,
) -> np.ndarray:
    """阈值候选：分数范围 [min,max] 的密集网格 +（可选）分数相邻中点 + 原始分数点。

    说明：
    - 不对阈值候选施加固定步长限制，避免漏掉最优阈值；
    - 网格用于补点；中点用于覆盖“刚好跨过某些样本分数”的最优阈值。
    """
    scores = np.asarray(y_score, dtype=np.float64)
    if scores.size == 0:
        return np.array([0.0], dtype=np.float64)
    lo = float(np.min(scores))
    hi = float(np.max(scores))
    u = np.unique(scores)
    mids = (
        (u[:-1] + u[1:]) / 2.0
        if include_midpoints and len(u) > 1
        else np.array([], dtype=np.float64)
    )
    if abs(hi - lo) < 1e-12:
        grid = np.array([lo], dtype=np.float64)
    else:
        grid = np.linspace(lo, hi, int(max(3, n_grid)), dtype=np.float64)
    cand = np.unique(np.concatenate([u, mids, grid, np.array([lo, hi])]))
    return np.sort(cand)


def max_recall_at_min_precision(
    y_true: List[int],
    y_score: List[float],
    min_precision: float,
    *,
    include_midpoints: bool = True,
    n_grid: int = 2001,
) -> Optional[Tuple[float, float, float, float, int, int, int, int]]:
    """在满足 precision >= min_precision 的阈值中，使 recall 最大；无可行阈值时返回 None。
    若多个阈值达到相同最大召回，优先取精确率更高者，再取阈值更高者（更保守、通常误报更少）。"""
    best: Optional[Tuple[float, float, float, int, int, int, int]] = None
    # (recall, precision, thr, tp, fp, fn, tn)
    for thr in _threshold_candidates(y_score, include_midpoints=include_midpoints, n_grid=n_grid):
        _, prec, rec, f1, tp, fp, fn, tn = evaluate(y_true, y_score, float(thr))
        if prec + 1e-12 < min_precision:
            continue
        if best is None:
            best = (rec, prec, float(thr), tp, fp, fn, tn)
        elif rec > best[0] + 1e-12:
            best = (rec, prec, float(thr), tp, fp, fn, tn)
        elif abs(rec - best[0]) <= 1e-12:
            if prec > best[1] + 1e-12:
                best = (rec, prec, float(thr), tp, fp, fn, tn)
            elif abs(prec - best[1]) <= 1e-12 and float(thr) > best[2]:
                best = (rec, prec, float(thr), tp, fp, fn, tn)
    if best is None:
        return None
    rec, prec, thr, tp, fp, fn, tn = best
    # 补算 f1
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return thr, rec, prec, f1, tp, fp, fn, tn


def plot_f1_curve(
    thresholds: np.ndarray,
    f1s: np.ndarray,
    *,
    save_path: str,
    best_thr: Optional[float] = None,
    title: str = "F1 vs Threshold",
) -> None:
    plt.figure(figsize=(8, 4))
    plt.plot(thresholds, f1s, linewidth=2)
    if best_thr is not None:
        plt.axvline(best_thr, color="red", linestyle="--", linewidth=1.5, label=f"best={best_thr:.3f}")
        plt.legend()
    plt.xlabel("threshold")
    plt.ylabel("f1")
    plt.ylim(0.0, 1.0)
    plt.grid(True, alpha=0.3)
    plt.title(title)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()


if __name__ == "__main__":
    try:
        # ======= 在这里修改路径和参数 =======
        normal_dir = r"D:\python_project\blade\DATA"
        test_dir = r"D:\python_project\blade\TEST"
        out_dir = r"D:\python_project\blade\outputs_knn2_linshi"
        model_name, img_size, batch_size, k = "vit_base_patch16_224", 512, 8, 9
        threshold = 0.5  # 阈值设置
        # 约束精确率、再最大化召回时扫描的最低精确率（比例）。
        # 按毕业设计展示友好：从 90% 开始，每 0.5% 一个档位（90.0%、90.5%、91.0%...）
        precision_floor_start = 0.90
        precision_floor_end = 1.00  # 不包含 100%
        precision_floor_step = 0.005
        # =====================================

        if not os.path.exists(normal_dir) or not os.path.exists(test_dir):
            raise FileNotFoundError("找不到指定的 normal 或 test 文件夹，请检查路径！")

        normal_paths = list_images(normal_dir)
        test_paths = list_images(test_dir)
        if not normal_paths: raise ValueError("正常样本目录下没有图片！")
        if not test_paths: raise ValueError("测试目录下没有图片！")

        # 1. 加载模型
        print(f"[{device}] 正在加载 {model_name} ...")
        model = ViTFeatureExtractor(model_name, img_size).to(device)

        # 2. 建库
        print(f"正在构建记忆库 ({len(normal_paths)} 张图) ...")
        memory = build_memory_bank(model, normal_paths, img_size, batch_size)
        index = build_faiss_index(memory)

        # 3. 批量推理
        os.makedirs(out_dir, exist_ok=True)
        print(f"开始批量处理 ({len(test_paths)} 张测试图) ...\n")

        y_true = []  # 真实标签
        y_score_raw = []  # 原始距离分数（未归一化）

        for idx, img_path in enumerate(test_paths):
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            out_path = os.path.join(out_dir, f"{base_name}_result.png")

            # 接收两个返回值
            amap, raw_score = compute_anomaly_map(model, index, img_path, img_size, k)
            visualize(img_path, amap, img_size, out_path)

            y_score_raw.append(raw_score)

            # 自动打标签
            file_name = os.path.basename(img_path).lower()
            if "blade" in file_name:
                y_true.append(0)
                status = "正常"
            else:
                y_true.append(1)
                status = "缺陷"

            print(f"[{idx + 1}/{len(test_paths)}] {base_name:<20} 原始距离分: {raw_score:.4f}  真实: {status}")

        # 4. 用 raw_score（原始距离分）做评估与阈值搜索
        if len(y_score_raw) > 0:
            y_score = y_score_raw[:]  # raw_score

            acc, prec, rec, f1, tp, fp, fn, tn = evaluate(y_true, y_score, threshold)
            print("\n" + "=" * 45)
            print(f"raw_score 判定阈值 Threshold: {threshold}")
            print(f"准确率 Accuracy:  {acc:.1%}  ({tp + tn}/{len(y_true)})")
            print(f"精确率 Precision: {prec:.1%}  (预测异常中，{tp}/{tp + fp}是对的)")
            print(f"召回率 Recall:    {rec:.1%}  (真异常中，找出了{tp}/{tp + fn})")
            print(f"F1 分数:         {f1:.1%}")
            print("=" * 45)

            include_mid = True
            best_thr, (b_acc, b_prec, b_rec, b_f1, b_tp, b_fp, b_fn, b_tn) = sweep_thresholds(
                y_true, y_score, include_midpoints=include_mid, n_grid=2001
            )
            print("\n" + "=" * 45)
            print(f"阈值扫描（F1 最优）Best Threshold: {best_thr:.3f}")
            print(f"准确率 Accuracy:  {b_acc:.1%}  ({b_tp + b_tn}/{len(y_true)})")
            print(f"精确率 Precision: {b_prec:.1%}  (预测异常中，{b_tp}/{b_tp + b_fp} 是对的)")
            print(f"召回率 Recall:    {b_rec:.1%}  (真异常中，找出了 {b_tp}/{b_tp + b_fn})")
            print(f"F1 分数:         {b_f1:.1%}")
            print(f"混淆矩阵: tp={b_tp}, fp={b_fp}, tn={b_tn}, fn={b_fn}")
            print("=" * 45)

            # 画 F1-阈值 曲线图：阈值在 raw_score 的 [min,max] 上取密集点，尽可能连续（用于展示）
            dense_points = 20001  # 越大越平滑，但计算更慢；2w点一般可接受
            lo = float(min(y_score))
            hi = float(max(y_score))
            if abs(hi - lo) < 1e-12:
                dense_thrs = np.array([lo], dtype=np.float64)
            else:
                dense_thrs = np.linspace(lo, hi, dense_points, dtype=np.float64)
            dense_f1s = []
            for thr in dense_thrs:
                _, _, _, f1v, *_ = evaluate(y_true, y_score, float(thr))
                dense_f1s.append(float(f1v))
            dense_f1s_np = np.asarray(dense_f1s, dtype=np.float64)
            dense_plot_path = os.path.join(out_dir, "f1_vs_threshold.png")
            plot_f1_curve(
                dense_thrs,
                dense_f1s_np,
                save_path=dense_plot_path,
                best_thr=best_thr,
                title=f"F1 vs raw_score threshold ({dense_points} points)",
            )
            print(f"已保存 F1 曲线图: {dense_plot_path}")

            print("\n" + "=" * 45)
            print("约束精确率 → 最大召回（raw_score，阈值在 [min,max] 网格+分数中点上搜索）")
            precision_floor_targets = np.arange(
                precision_floor_start,
                precision_floor_end + 1e-12,
                precision_floor_step,
                dtype=np.float64,
            )
            for p_min in precision_floor_targets:
                hit = max_recall_at_min_precision(
                    y_true, y_score, p_min, include_midpoints=include_mid, n_grid=2001
                )
                if hit is None:
                    print(f"  最低精确率 ≥ {p_min:.0%}: 无可行阈值（所有候选阈值下精确率均低于该要求）")
                    continue
                thr_h, rec_h, prec_h, f1_h, h_tp, h_fp, h_fn, h_tn = hit
                print(
                    f"  最低精确率 ≥ {p_min:.1%}:  Threshold={thr_h:.4f}  "
                    f"Recall={rec_h:.1%}  实际 Precision={prec_h:.1%}  F1={f1_h:.1%}  "
                    f"(tp={h_tp}, fp={h_fp}, tn={h_tn}, fn={h_fn})"
                )
            print("=" * 45)

    except Exception as e:
        print(f"\n运行失败: {e}")

    finally:
        input("\n按回车键退出...")
