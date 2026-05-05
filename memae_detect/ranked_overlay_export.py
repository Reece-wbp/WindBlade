from __future__ import annotations

"""
按 MemAE 推理异常分数排序，导出叠加图（与 infer._save_triptych_knn_style 第三联一致：0.6 RGB + 0.4 JET）。

在下方「仅改本节」填写路径后直接运行：
  python memae_detect/ranked_overlay_export.py
  或：python -m memae_detect.ranked_overlay_export

文件名：rank_{排名}_score_{异常值}.png（分数降序，rank0001 为最高异常分）

---------------------------------------------------------------------------
参数含义（与 infer.run_infer 默认一致；一般只改 image_dir / out_dir）

- image_dir：待测图片文件夹（同 infer 的 image_dir）。
- out_dir：本脚本输出的「按排名命名的叠加图」目录；会自动创建。
- recursive：是否递归子目录搜图；infer 无 CLI 时是 False，这里默认 False。
- ckpt / threshold_json：None 表示与 infer 相同，分别用
  memae_outputs/memae_best.pt、memae_outputs/threshold.json。
- score_type / topk_ratio / feat_w：None 表示不覆盖，完全按 threshold.json（及 ckpt 里 args）里记录的来打分，
  与 infer 里 threshold=None、score_type=None 等同。
- img_size / batch_size / num_workers：与 infer 默认 512 / 16 / 4 一致。
- clip_percentile：画热力前按像素误差做分位截断的上分位（默认 99），与 infer 的 heatmap_clip_percentile 一致，
  避免极大误差把整图压成一片色。
---------------------------------------------------------------------------
"""

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from memae_detect.dataset import BladeMemAEDataset, list_images
from memae_detect.model_factory import build_memblade_model
from memae_detect.score import image_recon_score


def _tensor_to_uint8_rgb(x: torch.Tensor) -> np.ndarray:
    x = x.detach().clamp(0, 1).mul(255).byte().cpu().numpy()
    return np.transpose(x, (1, 2, 0))


def save_overlay_from_err(
    src_rgb: np.ndarray,
    err_hw: torch.Tensor,
    save_path: str | Path,
    *,
    clip_percentile: float = 99.0,
) -> None:
    """src_rgb: uint8 (H,W,3) RGB；err_hw: (H,W) 像素误差。"""
    e = err_hw.detach().float().cpu().numpy()
    vmin = float(np.min(e))
    vmax = float(np.percentile(e, clip_percentile))
    if vmax <= vmin + 1e-12:
        vmax = vmin + 1e-12
    g = np.clip((e - vmin) / (vmax - vmin), 0.0, 1.0)

    img_bgr = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2BGR)
    heat_bgr = cv2.applyColorMap((g * 255.0 + 0.5).astype(np.uint8), cv2.COLORMAP_JET)
    overlay_bgr = (0.6 * img_bgr.astype(np.float32) + 0.4 * heat_bgr.astype(np.float32)).astype(np.uint8)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), overlay_bgr)


def run(
    *,
    image_dir: str,
    out_dir: str,
    recursive: bool = False,
    ckpt: str | None = None,
    threshold_json: str | None = None,
    score_type: str | None = None,
    topk_ratio: float | None = None,
    feat_w: float | None = None,
    img_size: int = 512,
    batch_size: int = 16,
    num_workers: int = 4,
    clip_percentile: float = 99.0,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = ckpt or str(_ROOT / "memae_outputs" / "memae_best.pt")
    thr_json = threshold_json or str(_ROOT / "memae_outputs" / "threshold.json")

    if not os.path.isfile(ckpt_path):
        raise SystemExit(f"找不到权重: {ckpt_path}")

    ckpt_obj = torch.load(ckpt_path, map_location=device)
    cfg = ckpt_obj.get("args", {})
    mem_size = cfg.get("mem_size", 64)
    model_variant = cfg.get("model", "base")
    feat_dim = int(cfg.get("feat_dim", 128))
    _score_type = cfg.get("score_type", "l1")
    _topk_ratio = cfg.get("topk_ratio", 0.02)
    _feat_w = float(cfg.get("feat_w", 1.0))

    if os.path.isfile(thr_json):
        with open(thr_json, encoding="utf-8") as f:
            meta = json.load(f)
        _score_type = meta.get("score_type", _score_type)
        _topk_ratio = float(meta.get("topk_ratio", _topk_ratio))
        _feat_w = float(meta.get("feat_w", _feat_w))

    if score_type is not None:
        _score_type = score_type
    if topk_ratio is not None:
        _topk_ratio = float(topk_ratio)
    if feat_w is not None:
        _feat_w = float(feat_w)

    model = build_memblade_model(
        model_variant, mem_size=mem_size, feat_dim=feat_dim, freeze_vgg=True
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

    records: list[tuple[str, float, np.ndarray, torch.Tensor]] = []
    st = (_score_type or "").lower().strip()
    with torch.no_grad():
        for x_in, tgt, paths in loader:
            x_in = x_in.to(device)
            tgt = tgt.to(device)
            recon, z, z_mem, _ = model(x_in, return_extra=True)

            if st == "mse":
                err = (recon - tgt) ** 2
            else:
                err = (recon - tgt).abs()
            err_map = err.mean(dim=1)

            if st in ("feat_l2", "combo"):
                s = image_recon_score(
                    recon, tgt, st, float(_topk_ratio), z=z, z_mem=z_mem, feat_w=float(_feat_w)
                )
            else:
                s = image_recon_score(recon, tgt, st, float(_topk_ratio))

            for j, p in enumerate(paths):
                sc = float(s[j].item())
                rgb = _tensor_to_uint8_rgb(tgt[j])
                records.append((p, sc, rgb, err_map[j].detach().cpu()))

    records.sort(key=lambda x: (-x[1], x[0]))
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    for rank, (p, sc, rgb, err_hw) in enumerate(records, start=1):
        name = f"rank_{rank:04d}_score_{sc:.6f}.png"
        dst = out_root / name
        save_overlay_from_err(rgb, err_hw, dst, clip_percentile=float(clip_percentile))
        print(f"[{rank:04d}/{len(records)}] {name}  <=  {p}")

    print(f"完成，共 {len(records)} 张，输出目录: {out_root.resolve()}")


if __name__ == "__main__":
    # ====================== 【仅改本节：与 infer._run_no_cli_config 对齐】 ======================
    image_dir = str(_ROOT / "TEST")
    out_dir = str(_ROOT / "ranked_overlays_memae")
    # 其余与 infer.run_infer 默认相同（ckpt/threshold/score 均不覆盖，见文件顶部说明）
    # ============================================================================================

    run(image_dir=image_dir, out_dir=out_dir)
