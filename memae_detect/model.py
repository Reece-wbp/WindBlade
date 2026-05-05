from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def _load_vgg16_first_blocks() -> nn.Sequential:
    try:
        w = models.VGG16_Weights.IMAGENET1K_V1
        vgg = models.vgg16(weights=w)
    except Exception:
        vgg = models.vgg16(pretrained=True)
    return nn.Sequential(vgg.features[0], vgg.features[1], vgg.features[2], vgg.features[3])


class MemoryModule(nn.Module):
    """
    与 MemAE 一致：对空间位置用 softmax 在记忆槽上做注意力，读出加权记忆向量。
    返回读出特征与注意力权重（用于熵正则）。
    """

    def __init__(self, mem_size: int, feat_dim: int, use_cosine: bool = True):
        super().__init__()
        self.mem_size = mem_size
        self.feat_dim = feat_dim
        self.use_cosine = use_cosine
        self.mem = nn.Parameter(torch.randn(mem_size, feat_dim))
        nn.init.xavier_uniform_(self.mem)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # z: [B, C, H, W]
        b, c, h, w = z.shape
        z_flat = z.permute(0, 2, 3, 1).contiguous().view(-1, c)

        if self.use_cosine:
            z_n = F.normalize(z_flat, dim=1)
            m_n = F.normalize(self.mem, dim=1)
            attn = torch.matmul(z_n, m_n.t()) / 0.1  # 温度，与常见实现一致
        else:
            attn = torch.matmul(z_flat, self.mem.t())

        attn = F.softmax(attn, dim=1)
        z_mem = torch.matmul(attn, self.mem)
        z_mem = z_mem.view(b, h, w, c).permute(0, 3, 1, 2).contiguous()
        return z_mem, attn


def attention_entropy(attn: torch.Tensor) -> torch.Tensor:
    """每个位置分布的熵，再对位置取均值。"""
    ent = -(attn * (attn + 1e-12).log()).sum(dim=1)
    return ent.mean()


class MemBladeAE(nn.Module):
    """
    风机叶片图像无监督异常检测用 MemAE：
    - VGG16 前几层提取浅层纹理特征（可冻结加速与稳定）
    - 卷积编码到瓶颈 -> 记忆读出 -> 解码重建 RGB [0,1]
    异常分数：推理阶段用像素级重建误差（L1 或 L2）聚合。
    """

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

        self.encoder = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, feat_dim, kernel_size=3, stride=2, padding=1),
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
