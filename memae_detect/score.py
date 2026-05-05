from __future__ import annotations

import torch


@torch.no_grad()
def image_recon_score(
    pred: torch.Tensor,
    tgt: torch.Tensor,
    score_type: str,
    topk_ratio: float,
    *,
    z: torch.Tensor | None = None,
    z_mem: torch.Tensor | None = None,
    feat_w: float = 1.0,
) -> torch.Tensor:
    """每张图一个标量分数（B,）。"""
    score_type = (score_type or "").lower().strip()

    def _reduce_map(err_map: torch.Tensor) -> torch.Tensor:
        # err_map: (B,H,W) -> (B,)
        b = err_map.shape[0]
        flat = err_map.view(b, -1)
        if topk_ratio < 1.0:
            k = max(1, int(flat.size(1) * topk_ratio))
            topk = torch.topk(flat, k, dim=1).values
            return topk.mean(dim=1)
        return flat.mean(dim=1)

    if score_type in ("mse", "l1"):
        if score_type == "mse":
            err = (pred - tgt) ** 2
        else:
            err = (pred - tgt).abs()
        return _reduce_map(err.mean(dim=1))

    if score_type in ("feat_l2", "feat"):
        if z is None or z_mem is None:
            raise ValueError("score_type=feat_l2 需要传入 z 与 z_mem")
        # (B,C,H,W) -> (B,H,W)
        err_map = (z - z_mem).pow(2).mean(dim=1)
        return _reduce_map(err_map) * float(feat_w)

    if score_type == "combo":
        if z is None or z_mem is None:
            raise ValueError("score_type=combo 需要传入 z 与 z_mem")
        pix = _reduce_map((pred - tgt).abs().mean(dim=1))
        feat = _reduce_map((z - z_mem).pow(2).mean(dim=1)) * float(feat_w)
        return pix + feat

    raise ValueError(score_type)
