from __future__ import annotations

"""
推理：对文件夹内图像打异常分数，并与 train 阶段保存的阈值比较。
直接运行，无需命令行！
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from memae_detect.dataset import BladeMemAEDataset, list_images
from memae_detect.model_factory import build_memblade_model
from memae_detect.score import image_recon_score


def _is_normal_by_name(path: str) -> bool:
    """
    评估用“伪真值”规则：
    - 文件名（不含目录）包含 blade（不区分大小写） => 健康(normal)
    - 否则 => 异常(anomaly)
    """
    name = Path(path).name.lower()
    return "blade" in name


def _safe_div(n: float, d: float) -> float:
    return float(n / d) if d != 0 else 0.0


def _metrics_from_labels(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    # 约定：1=anomaly, 0=normal
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    acc = _safe_div(tp + tn, tp + tn + fp + fn)
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)  # anomaly recall
    f1 = _safe_div(2 * prec * rec, prec + rec)
    return {
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }


def main() -> None:
    # ====================== 【在这里手动写路径】 ======================
    image_dir = r"D:/python_project/blade/TEST"  # 改成你自己的图片路径
    # =================================================================

    # 模型和阈值文件路径（默认不用改）
    ckpt_path = str(_ROOT / "memae_outputs" / "memae_best.pt")
    threshold_json = str(_ROOT / "memae_outputs" / "threshold.json")

    # 其他参数
    recursive = False
    img_size = 512
    batch_size = 16
    num_workers = 4
    out_csv = "result.csv"  # 输出结果表格，可改名字
    # 可选：手动覆盖阈值/分数聚合（想提升检出率时，优先从这里调整）
    threshold_override = None  # 例如 0.10；None 表示用 threshold.json
    score_type_override = None  # "l1" 或 "mse"；None 表示用 threshold.json/ckpt
    topk_ratio_override = None  # 例如 0.05 或 1.0；None 表示用 threshold.json/ckpt
    # 阈值扫描（推理只跑一遍，结束后统计不同阈值下的检出数量&指标）
    sweep_thresholds = [0.08, 0.09, 0.10, 0.11, 0.12]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.isfile(ckpt_path):
        raise SystemExit(f"找不到权重: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt.get("args", {})
    mem_size = cfg.get("mem_size", 64)
    model_variant = cfg.get("model", "base")
    feat_dim = int(cfg.get("feat_dim", 128))
    score_type = cfg.get("score_type", "l1")
    topk_ratio = cfg.get("topk_ratio", 0.02)

    thr = None
    if os.path.isfile(threshold_json):
        with open(threshold_json, encoding="utf-8") as f:
            meta = json.load(f)
        thr = float(meta.get("threshold", 0.0))
        score_type = meta.get("score_type", score_type)
        topk_ratio = float(meta.get("topk_ratio", topk_ratio))

    if threshold_override is not None:
        thr = float(threshold_override)
    if score_type_override is not None:
        score_type = score_type_override
    if topk_ratio_override is not None:
        topk_ratio = float(topk_ratio_override)

    model = build_memblade_model(
        model_variant, mem_size=mem_size, feat_dim=feat_dim, freeze_vgg=True
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    files = list_images(image_dir, recursive=recursive)
    if not files:
        raise SystemExit(f"目录下无图像: {image_dir}")

    ds = BladeMemAEDataset(files, img_size=img_size, train=False)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    rows: list[tuple[str, float, str]] = []
    # 为评估保留：path/score
    paths_all: list[str] = []
    scores_all: list[float] = []
    with torch.no_grad():
        for x_in, tgt, paths in loader:
            x_in = x_in.to(device)
            tgt = tgt.to(device)
            recon = model(x_in)
            s = image_recon_score(recon, tgt, score_type, topk_ratio)
            for p, sc in zip(paths, s.cpu().numpy().tolist()):
                label = "anomaly" if thr is not None and float(sc) > thr else ("normal" if thr is not None else "?")
                rows.append((p, float(sc), label))
                paths_all.append(p)
                scores_all.append(float(sc))
                print(f"{sc:.6f}\t{label}\t{p}")

    if out_csv:
        import csv
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["path", "score", "pred_label", "gt_label"])
            for p, sc, pred in rows:
                gt = "normal" if _is_normal_by_name(p) else "anomaly"
                w.writerow([p, sc, pred, gt])
        print(f"已写入 {out_csv}")

    if thr is not None:
        n_anom = sum(1 for _, _, lab in rows if lab == "anomaly")
        print(f"阈值={thr:.6f}  判为异常: {n_anom}/{len(rows)}")
    else:
        print("未找到 threshold.json，仅输出分数，未打标签。")

    # ====================== 评估：按文件名规则生成真值 ======================
    if scores_all:
        y_true = [0 if _is_normal_by_name(p) else 1 for p in paths_all]

        def _eval_at_threshold(t: float) -> tuple[int, dict[str, float]]:
            y_pred = [1 if sc > t else 0 for sc in scores_all]
            m = _metrics_from_labels(y_true, y_pred)
            return sum(y_pred), m

        if thr is not None:
            n_pred, m = _eval_at_threshold(float(thr))
            print("\n评估（真值规则：文件名含 blade=健康，否则=异常；1=异常）:")
            print(
                f"  thr={float(thr):.6f}  pred_anom={n_pred}/{len(scores_all)}  "
                f"acc={m['accuracy']:.4f}  prec={m['precision']:.4f}  rec={m['recall']:.4f}  f1={m['f1']:.4f}  "
                f"(tp={int(m['tp'])}, fp={int(m['fp'])}, tn={int(m['tn'])}, fn={int(m['fn'])})"
            )

        if sweep_thresholds:
            print("\n阈值扫描（推理只跑一遍）:")
            for t in sweep_thresholds:
                n_pred, m = _eval_at_threshold(float(t))
                print(
                    f"  thr={float(t):.6f}  pred_anom={n_pred}/{len(scores_all)}  "
                    f"acc={m['accuracy']:.4f}  prec={m['precision']:.4f}  rec={m['recall']:.4f}  f1={m['f1']:.4f}"
                )


if __name__ == "__main__":
    main()