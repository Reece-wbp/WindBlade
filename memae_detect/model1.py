from __future__ import annotations

"""
实验 model1：更深 VGG 前段（两次 MaxPool），在 128×128 上编码，保持与基线相同的记忆与解码上采样倍数。
相较仅 conv1_2，多了一级纹理/结构上下文，有时利于拉开正常与异常。
"""

import torch
import torch.nn as nn
from torchvision import models

from memae_detect.model import MemoryModule


def _load_vgg16_blocks_two_pools() -> nn.Sequential:
    """VGG16 features[0:10]：至第二个 MaxPool，输出约 128×128、128 通道（输入 512×512 时）。"""
    try:
        w = models.VGG16_Weights.IMAGENET1K_V1
        vgg = models.vgg16(weights=w)
    except Exception:
        vgg = models.vgg16(pretrained=True)
    return nn.Sequential(*list(vgg.features.children())[:10])


class MemBladeAE1(nn.Module):
    def __init__(
        self,
        mem_size: int = 64,
        feat_dim: int = 128,
        freeze_vgg: bool = True,
        use_cosine_memory: bool = True,
    ):
        super().__init__()
        self.feat_dim = feat_dim

        self.vgg_feat = _load_vgg16_blocks_two_pools()
        if freeze_vgg:
            for p in self.vgg_feat.parameters():
                p.requires_grad = False

        # 输入 128ch@128×128，无额外下采样，与基线瓶颈同分辨率
        self.encoder = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, feat_dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(feat_dim),
            nn.ReLU(inplace=True),
        )

        self.memory = MemoryModule(mem_size, feat_dim, use_cosine=use_cosine_memory)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(feat_dim, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def forward(
        self, x: torch.Tensor, return_extra: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.vgg_feat(x)
        z = self.encoder(feat)
        z_mem, attn = self.memory(z)
        recon = self.decoder(z_mem)
        if return_extra:
            return recon, z, z_mem, attn
        return recon
