from __future__ import annotations

"""
推理：对文件夹内图像打异常分数，并与 train 阶段保存的阈值比较。

  python -m memae_detect.infer --image_dir TEST --ckpt memae_outputs/memae_best.pt
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from PIL import Image

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from memae_detect.dataset import BladeMemAEDataset, list_images
from memae_detect.model_factory import build_memblade_model
from memae_detect.score import image_recon_score


def _parse_threshold_list(s: str) -> list[float]:
    s = (s or "").strip()
    if not s:
        return []
    parts = [p.strip() for p in s.split(",")]
    out: list[float] = []
    for p in parts:
        if not p:
            continue
        out.append(float(p))
    return out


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
    fpr = _safe_div(fp, fp + tn)
    fnr = _safe_div(fn, fn + tp)
    spec = _safe_div(tn, tn + fp)
    return {
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "fpr": fpr,
        "fnr": fnr,
        "specificity": spec,
    }


def _threshold_candidates(scores: list[float], *, n_grid: int = 2001, include_midpoints: bool = True) -> np.ndarray:
    """阈值候选：均匀网格 + 样本分数 +（可选）相邻中点，尽量不漏掉最优阈值。"""
    s = np.asarray(scores, dtype=np.float64)
    u = np.unique(s)
    parts = [u, np.linspace(float(np.min(u)), float(np.max(u)), int(max(3, n_grid)), dtype=np.float64)]
    if include_midpoints and len(u) > 1:
        mids = (u[:-1] + u[1:]) / 2.0
        parts.append(mids)
    cand = np.unique(np.concatenate(parts + [np.array([float(np.min(u)), float(np.max(u))], dtype=np.float64)]))
    return np.sort(cand)


def _eval_scores_at_threshold(y_true: list[int], scores: list[float], thr: float) -> dict[str, float]:
    """score > thr 判异常(1)。"""
    y_pred = [1 if sc > float(thr) else 0 for sc in scores]
    return _metrics_from_labels(y_true, y_pred)


def sweep_best_f1_threshold(
    y_true: list[int],
    scores: list[float],
    *,
    n_grid: int = 2001,
    include_midpoints: bool = True,
) -> tuple[float, dict[str, float]]:
    """扫描阈值，返回 F1 最优阈值与指标。"""
    best_thr = float(np.median(np.asarray(scores, dtype=np.float64)))
    best_m = {"f1": -1.0, "precision": -1.0, "recall": -1.0, "accuracy": -1.0, "tp": 0.0, "fp": 0.0, "tn": 0.0, "fn": 0.0}
    for thr in _threshold_candidates(scores, n_grid=n_grid, include_midpoints=include_midpoints):
        m = _eval_scores_at_threshold(y_true, scores, float(thr))
        if m["f1"] > best_m["f1"]:
            best_thr = float(thr)
            best_m = m
    return best_thr, best_m


def max_recall_at_min_precision(
    y_true: list[int],
    scores: list[float],
    min_precision: float,
    *,
    n_grid: int = 2001,
    include_midpoints: bool = True,
) -> tuple[float, dict[str, float]] | None:
    """在 precision >= min_precision 的阈值里，使 recall 最大；平局时优先 precision 更高，再优先阈值更高。"""
    best_thr: float | None = None
    best_m: dict[str, float] | None = None
    for thr in _threshold_candidates(scores, n_grid=n_grid, include_midpoints=include_midpoints):
        m = _eval_scores_at_threshold(y_true, scores, float(thr))
        if m["precision"] + 1e-12 < float(min_precision):
            continue
        if best_m is None:
            best_thr, best_m = float(thr), m
            continue
        if m["recall"] > best_m["recall"] + 1e-12:
            best_thr, best_m = float(thr), m
            continue
        if abs(m["recall"] - best_m["recall"]) <= 1e-12:
            if m["precision"] > best_m["precision"] + 1e-12:
                best_thr, best_m = float(thr), m
            elif abs(m["precision"] - best_m["precision"]) <= 1e-12 and float(thr) > float(best_thr):
                best_thr, best_m = float(thr), m
    if best_m is None or best_thr is None:
        return None
    return best_thr, best_m


def _maybe_save_f1_curve(
    *,
    y_true: list[int],
    scores: list[float],
    best_thr: float,
    save_path: str,
    points: int = 20001,
) -> bool:
    """保存 F1-阈值 曲线图；若 matplotlib 不可用则跳过。"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    lo = float(min(scores))
    hi = float(max(scores))
    if abs(hi - lo) < 1e-12:
        thrs = np.array([lo], dtype=np.float64)
    else:
        thrs = np.linspace(lo, hi, int(max(3, points)), dtype=np.float64)
    f1s = []
    for t in thrs:
        m = _eval_scores_at_threshold(y_true, scores, float(t))
        f1s.append(float(m["f1"]))
    f1s_np = np.asarray(f1s, dtype=np.float64)

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.figure(figsize=(10, 4))
    plt.plot(thrs, f1s_np, lw=1.2)
    plt.axvline(float(best_thr), color="red", linestyle="--", lw=1.0, label=f"best={best_thr:.4f}")
    plt.title(f"F1 vs score threshold ({len(thrs)} points)")
    plt.xlabel("threshold")
    plt.ylabel("F1")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=160)
    plt.close()
    return True


def _register_gt_key(m: dict[str, int], raw_path: str, label: int) -> None:
    p = raw_path.strip().strip('"')
    if not p:
        return
    m[p] = label
    m[Path(p).name] = label
    try:
        m[str(Path(p).resolve())] = label
    except OSError:
        pass


def _load_gt_csv(path: str) -> dict[str, int]:
    """path / filepath 列 + is_anomaly 或 label 列（0/1 或 normal/anomaly）。"""
    m: dict[str, int] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("gt_csv 无表头或为空")
        cols = {c.strip().lower(): c for c in reader.fieldnames if c}
        path_col = cols.get("path") or cols.get("filepath") or cols.get("file")
        lab_col = cols.get("is_anomaly") or cols.get("label") or cols.get("anomaly")
        if not path_col or not lab_col:
            raise ValueError("gt_csv 需要列 path（或 filepath）与 is_anomaly（或 label）")
        for row in reader:
            raw = (row.get(path_col) or "").strip()
            if not raw:
                continue
            v = (row.get(lab_col) or "").strip().lower()
            if v in ("1", "true", "yes", "anomaly", "abnormal", "pos", "positive"):
                lab = 1
            elif v in ("0", "false", "no", "normal", "neg", "negative"):
                lab = 0
            else:
                try:
                    lab = 1 if int(float(v)) != 0 else 0
                except ValueError:
                    continue
            _register_gt_key(m, raw, lab)
    return m


def _gt_label_for_image(img_path: str, gt_map: dict[str, int], default: int = 0) -> int:
    if img_path in gt_map:
        return gt_map[img_path]
    name = Path(img_path).name
    if name in gt_map:
        return gt_map[name]
    try:
        r = str(Path(img_path).resolve())
        if r in gt_map:
            return gt_map[r]
    except OSError:
        pass
    return default


def _load_anomaly_list(path: str) -> set[str]:
    keys: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip().strip('"')
            if not s or s.startswith("#"):
                continue
            keys.add(s)
            keys.add(Path(s).name)
            try:
                keys.add(str(Path(s).resolve()))
            except OSError:
                pass
    return keys


def _is_in_anomaly_list(img_path: str, keys: set[str]) -> bool:
    if img_path in keys:
        return True
    if Path(img_path).name in keys:
        return True
    try:
        if str(Path(img_path).resolve()) in keys:
            return True
    except OSError:
        pass
    return False


def _build_y_true(
    paths_all: list[str],
    *,
    eval_by_name: bool,
    anomaly_list_file: str,
    gt_csv: str,
) -> tuple[list[int] | None, str]:
    if gt_csv:
        if not os.path.isfile(gt_csv):
            raise SystemExit(f"找不到 gt_csv: {gt_csv}")
        gmap = _load_gt_csv(gt_csv)
        y = [_gt_label_for_image(p, gmap, default=0) for p in paths_all]
        n_pos = sum(y)
        return y, f"gt_csv（未出现在表中的样本视为 normal），gt 异常数={n_pos}"
    if anomaly_list_file:
        if not os.path.isfile(anomaly_list_file):
            raise SystemExit(f"找不到 anomaly_list: {anomaly_list_file}")
        keys = _load_anomaly_list(anomaly_list_file)
        y = [1 if _is_in_anomaly_list(p, keys) else 0 for p in paths_all]
        n_pos = sum(y)
        return y, f"anomaly_list（列出的为异常），gt 异常数={n_pos}"
    if eval_by_name:
        y = [0 if _is_normal_by_name(p) else 1 for p in paths_all]
        n_pos = sum(y)
        return y, f"文件名规则（含 blade=健康），gt 异常数={n_pos}"
    return None, ""


def run_infer(
    *,
    image_dir: str,
    recursive: bool = False,
    ckpt: str | None = None,
    threshold_json: str | None = None,
    threshold: float | None = None,
    score_type: str | None = None,
    topk_ratio: float | None = None,
    feat_w: float | None = None,
    img_size: int = 512,
    batch_size: int = 16,
    num_workers: int = 4,
    out_csv: str = "",
    heatmap_dir: str = "",
    heatmap_alpha: float = 0.45,
    heatmap_clip_percentile: float = 99.0,
    sweep_thresholds: str = "0.08,0.09,0.10,0.11,0.12",
    sweep_out_json: str = "",
    eval_by_name: bool = False,
    anomaly_list_file: str = "",
    gt_csv: str = "",
    # 额外输出：对齐 KNN_V2 的“阈值扫描（F1 最优）/ 约束精确率→最大召回 / F1 曲线图”
    extra_report: bool = True,
    precision_floor_start: float = 0.90,
    precision_floor_end: float = 1.00,
    precision_floor_step: float = 0.005,
    f1_curve_points: int = 20001,
    f1_curve_name: str = "f1_vs_threshold.png",
    # 探究：一次前向同时计算多组 score 配置并对比输出（不重复跑模型）
    explore_presets: list[dict[str, float | str]] | None = None,
    explore_precision_targets: tuple[float, float] = (0.92, 0.95),
) -> None:
    """
    不依赖命令行参数的推理入口。你可以在代码里直接调用它。

    真值优先级：gt_csv > anomaly_list_file > eval_by_name。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = ckpt or str(_ROOT / "memae_outputs" / "memae_best.pt")
    thr_json = threshold_json or str(_ROOT / "memae_outputs" / "threshold.json")

    if not os.path.isfile(ckpt_path):
        raise SystemExit(f"找不到权重: {ckpt_path}")

    ckpt_obj = torch.load(ckpt_path, map_location=device)
    cfg = ckpt_obj.get("args", {})
    mem_size = cfg.get("mem_size", 64)
    _model_variant = cfg.get("model", "base")
    _feat_dim = int(cfg.get("feat_dim", 128))
    _score_type = cfg.get("score_type", "l1")
    _topk_ratio = cfg.get("topk_ratio", 0.02)
    _feat_w = float(cfg.get("feat_w", 1.0))

    thr = None
    if os.path.isfile(thr_json):
        with open(thr_json, encoding="utf-8") as f:
            meta = json.load(f)
        thr = float(meta.get("threshold", 0.0))
        _score_type = meta.get("score_type", _score_type)
        _topk_ratio = float(meta.get("topk_ratio", _topk_ratio))
        _feat_w = float(meta.get("feat_w", _feat_w))

    if threshold is not None:
        thr = float(threshold)
    if score_type is not None:
        _score_type = score_type
    if topk_ratio is not None:
        _topk_ratio = float(topk_ratio)
    if feat_w is not None:
        _feat_w = float(feat_w)

    model = build_memblade_model(
        _model_variant, mem_size=mem_size, feat_dim=_feat_dim, freeze_vgg=True
    ).to(device)
    model.load_state_dict(ckpt_obj["model"])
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

    _heatmap_dir = Path(heatmap_dir) if heatmap_dir else None
    if _heatmap_dir is not None:
        _heatmap_dir.mkdir(parents=True, exist_ok=True)

    rows: list[tuple[str, float, str]] = []
    paths_all: list[str] = []
    scores_all: list[float] = []
    explore_scores: dict[str, list[float]] = {}
    with torch.no_grad():
        for x_in, tgt, paths in loader:
            x_in = x_in.to(device)
            tgt = tgt.to(device)
            # 统一一次前向拿到 recon/z/z_mem，便于后面做多配置探究（不重复跑模型）
            recon, z, z_mem, _ = model(x_in, return_extra=True)

            def _score_one(score_type_x: str, topk_ratio_x: float, feat_w_x: float) -> torch.Tensor:
                st = (score_type_x or "").lower().strip()
                if st in ("feat_l2", "combo"):
                    return image_recon_score(
                        recon,
                        tgt,
                        st,
                        float(topk_ratio_x),
                        z=z,
                        z_mem=z_mem,
                        feat_w=float(feat_w_x),
                    )
                return image_recon_score(recon, tgt, st, float(topk_ratio_x))

            s = _score_one(_score_type, _topk_ratio, _feat_w)

            if _heatmap_dir is not None:
                if _score_type == "mse":
                    err = (recon - tgt) ** 2
                else:
                    err = (recon - tgt).abs()
                err_map = err.mean(dim=1)  # (B,H,W)

            for p, sc in zip(paths, s.cpu().numpy().tolist()):
                label = "anomaly" if thr is not None and float(sc) > thr else ("normal" if thr is not None else "?")
                rows.append((p, float(sc), label))
                paths_all.append(p)
                scores_all.append(float(sc))
                print(f"{sc:.6f}\t{label}\t{p}")

            # 多组 preset 的分数（只存标量，不存整图误差，内存友好）
            if explore_presets:
                for preset in explore_presets:
                    pst = str(preset.get("score_type", _score_type))
                    ptk = float(preset.get("topk_ratio", _topk_ratio))
                    pfw = float(preset.get("feat_w", _feat_w))
                    key = f"{pst}|topk={ptk:g}|feat_w={pfw:g}"
                    ss = _score_one(pst, ptk, pfw)
                    explore_scores.setdefault(key, []).extend(ss.cpu().numpy().tolist())

            if _heatmap_dir is not None:
                for i, p in enumerate(paths):
                    stem = Path(p).stem
                    src_rgb = _tensor_to_uint8_rgb(tgt[i])
                    tri_path = _heatmap_dir / f"{stem}_result.png"
                    _save_triptych_knn_style(
                        tri_path,
                        src_rgb,
                        err_map[i],
                        clip_percentile=float(heatmap_clip_percentile),
                    )

    y_true, y_true_desc = _build_y_true(
        paths_all,
        eval_by_name=eval_by_name,
        anomaly_list_file=anomaly_list_file,
        gt_csv=gt_csv,
    )

    if out_csv:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if y_true is not None:
                w.writerow(["path", "score", "pred_label", "gt_label"])
                for i, (p, sc, pred) in enumerate(rows):
                    gt = "anomaly" if y_true[i] else "normal"
                    w.writerow([p, sc, pred, gt])
            else:
                w.writerow(["path", "score", "label"])
                w.writerows(rows)
        print(f"已写入 {out_csv}")

    if thr is not None:
        n_anom = sum(1 for _, _, lab in rows if lab == "anomaly")
        print(f"阈值={thr:.6f}  判为异常: {n_anom}/{len(rows)}")
    else:
        print("未找到 threshold.json，仅输出分数，未打标签。")

    sweep = _parse_threshold_list(sweep_thresholds)
    if sweep and scores_all:
        sweep = sorted(set(float(t) for t in sweep))

        print("\n阈值扫描（score > threshold 判异常）:")
        if y_true is not None:
            print(f"  真值: {y_true_desc}")
        for t in sweep:
            cnt = sum(1 for sc in scores_all if sc > t)
            if y_true is None:
                print(f"  thr={t:.6f} -> anomaly {cnt}/{len(scores_all)}")
            else:
                y_pred = [1 if sc > t else 0 for sc in scores_all]
                m = _metrics_from_labels(y_true, y_pred)
                print(
                    f"  thr={t:.6f} -> pred_anom {cnt}/{len(scores_all)}  "
                    f"acc={m['accuracy']:.4f}  prec={m['precision']:.4f}  rec={m['recall']:.4f}  f1={m['f1']:.4f}  "
                    f"fpr={m['fpr']:.4f}  fnr={m['fnr']:.4f}"
                )

        if sweep_out_json:
            out: dict[str, object] = {
                "n_images": len(scores_all),
                "sweep_thresholds": sweep,
                "counts": {f"{t:.6f}": int(sum(1 for sc in scores_all if sc > t)) for t in sweep},
                "using_threshold": float(thr) if thr is not None else None,
                "score_type": _score_type,
                "topk_ratio": float(_topk_ratio),
                "eval_by_name": bool(eval_by_name),
                "gt_csv": gt_csv or None,
                "anomaly_list_file": anomaly_list_file or None,
                "y_true_desc": y_true_desc or None,
            }
            if y_true is not None:
                out["metrics"] = {
                    f"{t:.6f}": _metrics_from_labels(y_true, [1 if sc > t else 0 for sc in scores_all]) for t in sweep
                }
            with open(sweep_out_json, "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, indent=2)
            print(f"已写入阈值扫描: {sweep_out_json}")

    if y_true is not None and (thr is not None) and scores_all:
        y_pred = [1 if sc > float(thr) else 0 for sc in scores_all]
        m = _metrics_from_labels(y_true, y_pred)
        pred_anom = sum(y_pred)
        print("\n评估（1=异常；含 tp/fp/tn/fn、fpr=正常误报率、fnr=漏检率）:")
        print(f"  真值: {y_true_desc}")
        print(
            f"  thr={float(thr):.6f}  pred_anom={pred_anom}/{len(scores_all)}  "
            f"acc={m['accuracy']:.4f}  prec={m['precision']:.4f}  rec={m['recall']:.4f}  f1={m['f1']:.4f}  "
            f"fpr={m['fpr']:.4f}  fnr={m['fnr']:.4f}  spec={m['specificity']:.4f}  "
            f"(tp={int(m['tp'])}, fp={int(m['fp'])}, tn={int(m['tn'])}, fn={int(m['fn'])})"
        )

        if extra_report:
            print("\n" + "=" * 45)
            print(f"raw_score 判定阈值 Threshold: {float(thr):.6f}")
            print(f"准确率 Accuracy:  {m['accuracy']:.1%}  ({int(m['tp']) + int(m['tn'])}/{len(y_true)})")
            print(f"精确率 Precision: {m['precision']:.1%}  (预测异常中，{int(m['tp'])}/{int(m['tp']) + int(m['fp'])}是对的)")
            print(f"召回率 Recall:    {m['recall']:.1%}  (真异常中，找出了{int(m['tp'])}/{int(m['tp']) + int(m['fn'])})")
            print(f"F1 分数:         {m['f1']:.1%}")
            print("=" * 45)

            # ====================== 探究：多配置对比（不重复前向） ======================
            if explore_presets and explore_scores:
                print("\n" + "=" * 45)
                print("多配置探究（同一次前向输出，比较不同 score_type/topk_ratio/feat_w 的阈值表现）")
                print(f"  真值: {y_true_desc}")
                # 按目标精确率打印关键行，便于你直接看 FP 是否显著下降
                for key, scs in explore_scores.items():
                    print(f"\n[{key}] n={len(scs)}")
                    # F1 最优（用于快速看“分数是否有区分度”）
                    bthr, bm = sweep_best_f1_threshold(y_true, scs, include_midpoints=True, n_grid=2001)
                    print(
                        f"  F1 最优: thr={bthr:.4f}  prec={bm['precision']:.1%}  rec={bm['recall']:.1%}  f1={bm['f1']:.1%}  "
                        f"(tp={int(bm['tp'])}, fp={int(bm['fp'])}, tn={int(bm['tn'])}, fn={int(bm['fn'])})"
                    )
                    for p_min in explore_precision_targets:
                        hit = max_recall_at_min_precision(y_true, scs, float(p_min), include_midpoints=True, n_grid=2001)
                        if hit is None:
                            print(f"  约束精确率≥{p_min:.0%}: 无可行阈值")
                            continue
                        thr_h, mh = hit
                        print(
                            f"  约束精确率≥{p_min:.0%}: thr={thr_h:.4f}  "
                            f"rec={mh['recall']:.1%}  实际prec={mh['precision']:.1%}  f1={mh['f1']:.1%}  "
                            f"(fp={int(mh['fp'])}, fn={int(mh['fn'])}, tp={int(mh['tp'])}, tn={int(mh['tn'])})"
                        )
                print("\n" + "=" * 45)

            best_thr, best_m = sweep_best_f1_threshold(y_true, scores_all, include_midpoints=True, n_grid=2001)
            print("\n" + "=" * 45)
            print(f"阈值扫描（F1 最优）Best Threshold: {best_thr:.3f}")
            print(f"准确率 Accuracy:  {best_m['accuracy']:.1%}  ({int(best_m['tp']) + int(best_m['tn'])}/{len(y_true)})")
            print(
                f"精确率 Precision: {best_m['precision']:.1%}  (预测异常中，{int(best_m['tp'])}/{int(best_m['tp']) + int(best_m['fp'])} 是对的)"
            )
            print(f"召回率 Recall:    {best_m['recall']:.1%}  (真异常中，找出了 {int(best_m['tp'])}/{int(best_m['tp']) + int(best_m['fn'])})")
            print(f"F1 分数:         {best_m['f1']:.1%}")
            print(
                f"混淆矩阵: tp={int(best_m['tp'])}, fp={int(best_m['fp'])}, tn={int(best_m['tn'])}, fn={int(best_m['fn'])}"
            )
            print("=" * 45)

            # 保存 F1-阈值 曲线图到“最接近输出”的目录
            report_dir = "."
            if out_csv:
                report_dir = str(Path(out_csv).resolve().parent)
            elif heatmap_dir:
                report_dir = str(Path(heatmap_dir).resolve())
            curve_path = str(Path(report_dir) / f1_curve_name)
            if _maybe_save_f1_curve(y_true=y_true, scores=scores_all, best_thr=best_thr, save_path=curve_path, points=int(f1_curve_points)):
                print(f"已保存 F1 曲线图: {curve_path}")

            print("\n" + "=" * 45)
            print("约束精确率 → 最大召回（raw_score，阈值在 [min,max] 网格+分数中点上搜索）")
            for p_min in np.arange(
                float(precision_floor_start),
                float(precision_floor_end) + 1e-12,
                float(precision_floor_step),
                dtype=np.float64,
            ):
                hit = max_recall_at_min_precision(y_true, scores_all, float(p_min), include_midpoints=True, n_grid=2001)
                if hit is None:
                    print(f"  最低精确率 ≥ {p_min:.0%}: 无可行阈值（所有候选阈值下精确率均低于该要求）")
                    continue
                thr_h, mh = hit
                print(
                    f"  最低精确率 ≥ {p_min:.1%}:  Threshold={thr_h:.4f}  "
                    f"Recall={mh['recall']:.1%}  实际 Precision={mh['precision']:.1%}  F1={mh['f1']:.1%}  "
                    f"(tp={int(mh['tp'])}, fp={int(mh['fp'])}, tn={int(mh['tn'])}, fn={int(mh['fn'])})"
                )
            print("=" * 45)


def _run_no_cli_config() -> None:
    # ====================== 【仅改本节：无命令行，路径写死在代码里】 ======================
    image_dir = str(_ROOT / "TEST")
    # 仅三联图 {stem}_result.png 保存目录
    heatmap_dir = str(_ROOT / "memae_hotmap")
    # 分数 CSV、阈值扫描 JSON、F1 曲线图：默认与热力图同目录，便于打包
    out_csv = str(Path(heatmap_dir) / "scores.csv")
    sweep_out_json = str(Path(heatmap_dir) / "threshold_sweep.json")
    # ====================================================================================

    run_infer(
        image_dir=image_dir,
        recursive=False,
        out_csv=out_csv,
        eval_by_name=True,
        heatmap_dir=heatmap_dir,
        sweep_out_json=sweep_out_json,
        sweep_thresholds="",
        # 可选：覆盖阈值/聚合方式
        # - threshold=None：使用 threshold.json（推荐，保证与训练记录一致）
        # - score_type/topk_ratio/feat_w 也同理：不传则用 threshold.json/ckpt 里记录的值
        threshold=None,
        score_type=None,
        topk_ratio=None,
        feat_w=None,
        # 对齐 KNN_V2 输出风格
        extra_report=True,
        # ========== 自动探究：一次前向，对比多组打分配置 ==========
        # 你现在的痛点是 FP 太大，所以这里默认主要探究：更“小区域聚合”的 topk，以及 combo/feat 让异常更容易拉开。
        explore_presets=[
            {"score_type": "l1", "topk_ratio": 0.10, "feat_w": 1.0},
            {"score_type": "l1", "topk_ratio": 0.05, "feat_w": 1.0},
            {"score_type": "l1", "topk_ratio": 0.02, "feat_w": 1.0},
            {"score_type": "mse", "topk_ratio": 0.02, "feat_w": 1.0},
            {"score_type": "feat_l2", "topk_ratio": 0.05, "feat_w": 0.5},
            {"score_type": "feat_l2", "topk_ratio": 0.05, "feat_w": 1.0},
            {"score_type": "feat_l2", "topk_ratio": 0.05, "feat_w": 2.0},
            {"score_type": "combo", "topk_ratio": 0.02, "feat_w": 0.5},
            {"score_type": "combo", "topk_ratio": 0.02, "feat_w": 1.0},
            {"score_type": "combo", "topk_ratio": 0.02, "feat_w": 2.0},
        ],
        # 只打印两条关键约束线，避免刷屏；你更关注 FP，就把 0.95 留着
        explore_precision_targets=(0.92, 0.95),
    )


def _tensor_to_uint8_rgb(x: torch.Tensor) -> np.ndarray:
    """x: (3,H,W) in [0,1] -> uint8 RGB (H,W,3)."""
    x = x.detach().clamp(0, 1).mul(255).byte().cpu().numpy()
    return np.transpose(x, (1, 2, 0))


def _save_triptych_knn_style(
    save_path: str | Path,
    src_rgb: np.ndarray,
    err_map: torch.Tensor,
    *,
    clip_percentile: float = 99.0,
) -> None:
    """
    与 KNN2/KNN_V2.py 中 visualize() 一致：三联图 Original | Anomaly Map (jet) | Overlay，
    中间为按 clip_percentile 截断归一化到 [0,1] 的误差图；叠加为 0.6×原图 + 0.4×JET 热力（BGR 空间）。
    """
    import cv2
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    e = err_map.detach().float().cpu().numpy()
    vmin = float(np.min(e))
    vmax = float(np.percentile(e, clip_percentile))
    if vmax <= vmin + 1e-12:
        vmax = vmin + 1e-12
    g = np.clip((e - vmin) / (vmax - vmin), 0.0, 1.0)

    img_bgr = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2BGR)
    heat_bgr = cv2.applyColorMap((g * 255.0 + 0.5).astype(np.uint8), cv2.COLORMAP_JET)
    overlay_bgr = (0.6 * img_bgr.astype(np.float32) + 0.4 * heat_bgr.astype(np.float32)).astype(np.uint8)
    overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.title("Original")
    plt.imshow(src_rgb)
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("Anomaly Map")
    plt.imshow(g, cmap="jet", vmin=0.0, vmax=1.0)
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title("Overlay")
    plt.imshow(overlay_rgb)
    plt.axis("off")

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(save_path), dpi=150)
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_dir", type=str, required=True, help="待检测图像目录")
    ap.add_argument("--recursive", action="store_true")
    ap.add_argument("--ckpt", type=str, default=str(_ROOT / "memae_outputs" / "memae_best.pt"))
    ap.add_argument("--threshold_json", type=str, default=str(_ROOT / "memae_outputs" / "threshold.json"))
    ap.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="可选：手动覆盖异常阈值（score > threshold 判异常）。若不传则使用 threshold_json。",
    )
    ap.add_argument(
        "--score_type",
        type=str,
        default=None,
        choices=["l1", "mse", "feat_l2", "combo"],
        help="可选：覆盖分数类型（默认使用阈值文件/权重里记录的值）。",
    )
    ap.add_argument(
        "--topk_ratio",
        type=float,
        default=None,
        help="可选：覆盖 topk 聚合比例（例如 0.02/0.05/0.1/1.0）。",
    )
    ap.add_argument(
        "--feat_w",
        type=float,
        default=None,
        help="可选：覆盖 feat_w（score_type=feat_l2/combo 时生效，默认从 threshold.json/ckpt 读取）。",
    )
    ap.add_argument("--img_size", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--out_csv", type=str, default="", help="可选，保存 path,score,label")
    ap.add_argument(
        "--eval_by_name",
        action="store_true",
        help="可选：按文件名生成真值评估（文件名含 blade=健康，否则=异常），输出 acc/prec/rec/f1",
    )
    ap.add_argument(
        "--anomaly_list",
        type=str,
        default="",
        help="可选：文本文件，每行一张异常图的路径或文件名（# 开头为注释）；未列出的样本视为 normal。与 --gt_csv 同时存在时以 gt_csv 为准。",
    )
    ap.add_argument(
        "--gt_csv",
        type=str,
        default="",
        help="可选：CSV 真值表，需含 path（或 filepath）与 is_anomaly（或 label）列；未出现的样本视为 normal。",
    )
    ap.add_argument(
        "--heatmap_dir",
        type=str,
        default="",
        help="可选：仅保存与 KNN_V2 一致的三联图 {stem}_result.png（Original/Anomaly Map/Overlay）",
    )
    ap.add_argument(
        "--heatmap_alpha",
        type=float,
        default=0.45,
        help="已保留参数（三联图内叠加固定为 0.6:0.4，本项当前不参与保存）",
    )
    ap.add_argument(
        "--heatmap_clip_percentile",
        type=float,
        default=99.0,
        help="热力图归一化时对误差做分位截断，避免极值压缩整体对比度",
    )
    ap.add_argument(
        "--sweep_thresholds",
        type=str,
        default="0.08,0.09,0.10,0.11,0.12",
        help="可选：推理结束后对这些阈值做检出数量统计（逗号分隔）。留空则不统计。",
    )
    ap.add_argument(
        "--sweep_out_json",
        type=str,
        default="",
        help="可选：保存阈值扫描统计 JSON（默认不保存）。",
    )
    ap.add_argument(
        "--extra_report",
        action="store_true",
        help="额外打印：固定阈值、F1 最优阈值、精确率约束下最大召回，并保存 F1-阈值曲线图（对齐 KNN_V2 输出风格）。",
    )
    ap.add_argument("--precision_floor_start", type=float, default=0.90, help="精确率约束扫描起点（默认 0.90）")
    ap.add_argument("--precision_floor_end", type=float, default=1.00, help="精确率约束扫描终点（默认 1.00）")
    ap.add_argument("--precision_floor_step", type=float, default=0.005, help="精确率约束扫描步长（默认 0.005=0.5%）")
    ap.add_argument("--f1_curve_points", type=int, default=20001, help="保存 F1 曲线图时的阈值采样点数")
    ap.add_argument("--f1_curve_name", type=str, default="f1_vs_threshold.png", help="F1 曲线图文件名（保存到输出目录）")
    args = ap.parse_args()

    # 统一走 run_infer，避免 CLI 与“直接运行”两套逻辑输出不一致
    run_infer(
        image_dir=args.image_dir,
        recursive=bool(args.recursive),
        ckpt=str(args.ckpt),
        threshold_json=str(args.threshold_json),
        threshold=args.threshold,
        score_type=args.score_type,
        topk_ratio=args.topk_ratio,
        feat_w=args.feat_w,
        img_size=int(args.img_size),
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        out_csv=str(args.out_csv or ""),
        heatmap_dir=str(args.heatmap_dir or ""),
        heatmap_alpha=float(args.heatmap_alpha),
        heatmap_clip_percentile=float(args.heatmap_clip_percentile),
        sweep_thresholds=str(args.sweep_thresholds or ""),
        sweep_out_json=str(args.sweep_out_json or ""),
        eval_by_name=bool(args.eval_by_name),
        anomaly_list_file=str(args.anomaly_list or ""),
        gt_csv=str(args.gt_csv or ""),
        extra_report=bool(args.extra_report),
        precision_floor_start=float(args.precision_floor_start),
        precision_floor_end=float(args.precision_floor_end),
        precision_floor_step=float(args.precision_floor_step),
        f1_curve_points=int(args.f1_curve_points),
        f1_curve_name=str(args.f1_curve_name),
    )
    return


if __name__ == "__main__":
    # 直接双击 / python memae_detect/infer.py：仅走下方代码内路径，不解析命令行。
    # 若需命令行模式，可临时改为：import sys; sys.argv = ["infer", "--image_dir", "...", ...]; main()
    _run_no_cli_config()
