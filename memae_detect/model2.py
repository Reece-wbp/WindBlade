from __future__ import annotations

"""
实验 model2：浅层 VGG + 编码器拆段，在 256×256 保留 skip，解码第一层上采样后与 skip 融合再重建。
缓解纯瓶颈重建对细小高频细节的过度平滑，便于裂纹等区域保留更高误差。
"""

import torch
import torch.nn as nn

from memae_detect.model import MemoryModule, _load_vgg16_first_blocks


class MemBladeAE2(nn.Module):
    def __init__(
        self,
        mem_size: int = 64,
        feat_dim: int = 128,
        freeze_vgg: bool = True,
        use_cosine_memory: bool = True,
    ):
        super().__init__()
        self.feat_dim = feat_dim

        self.vgg_feat = _load_vgg16_first_blocks()
        if freeze_vgg:
            for p in self.vgg_feat.parameters():
                p.requires_grad = False

        self.enc1 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(64, feat_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(feat_dim),
            nn.ReLU(inplace=True),
        )

        self.memory = MemoryModule(mem_size, feat_dim, use_cosine=use_cosine_memory)

        self.dec_up1 = nn.Sequential(
            nn.ConvTranspose2d(feat_dim, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.dec_fuse = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.dec_up2 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.dec_out = nn.Sequential(
            nn.ConvTranspose2d(32, 3, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def forward(
        self, x: torch.Tensor, return_extra: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.vgg_feat(x)
        skip = self.enc1(feat)
        z = self.enc2(skip)
        z_mem, attn = self.memory(z)
        u = self.dec_up1(z_mem)
        u = torch.cat([u, skip], dim=1)
        u = self.dec_fuse(u)
        u = self.dec_up2(u)
        recon = self.dec_out(u)
        if return_extra:
            return recon, z, z_mem, attn
        return recon
