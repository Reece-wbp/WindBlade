from __future__ import annotations

import torch.nn as nn


def build_memblade_model(
    variant: str,
    *,
    mem_size: int,
    feat_dim: int,
    freeze_vgg: bool = True,
) -> nn.Module:
    """
    variant:
      - base: 原 MemBladeAE
      - model1: 更深 VGG（两次池化特征）
      - model2: U-Net 式 skip@256×256
    """
    v = (variant or "base").strip().lower()
    if v in ("base", "default", "memblade"):
        from memae_detect.model import MemBladeAE

        return MemBladeAE(mem_size=mem_size, feat_dim=feat_dim, freeze_vgg=freeze_vgg)
    if v == "model1":
        from memae_detect.model1 import MemBladeAE1

        return MemBladeAE1(mem_size=mem_size, feat_dim=feat_dim, freeze_vgg=freeze_vgg)
    if v == "model2":
        from memae_detect.model2 import MemBladeAE2

        return MemBladeAE2(mem_size=mem_size, feat_dim=feat_dim, freeze_vgg=freeze_vgg)
    raise ValueError(f"未知 model 变体: {variant!r}，可选 base / model1 / model2")
