from __future__ import annotations

import os
import random
from typing import List, Tuple

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def list_images(root: str, recursive: bool = False) -> List[str]:
    files: List[str] = []
    if recursive:
        for dirpath, _, fnames in os.walk(root):
            for name in fnames:
                if name.lower().endswith(IMG_EXTS):
                    files.append(os.path.join(dirpath, name))
    else:
        for name in os.listdir(root):
            p = os.path.join(root, name)
            if os.path.isfile(p) and name.lower().endswith(IMG_EXTS):
                files.append(p)
    files.sort()
    return files


class BladeMemAEDataset(Dataset):
    """
    仅 RGB，[0,1]。
    训练：对输入做颜色抖动与噪声，目标为与输入几何对齐的干净图（同翻转）。
    """

    def __init__(
        self,
        files: List[str],
        img_size: int = 256,
        train: bool = True,
        hflip_p: float = 0.5,
        color_jitter: bool = True,
        noise_std: float = 0.06,
    ):
        self.files = files
        self.img_size = img_size
        self.train = train
        self.hflip_p = hflip_p
        self.color_jitter = color_jitter
        self.noise_std = noise_std

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        path = self.files[idx]
        img = Image.open(path).convert("RGB")
        img = TF.resize(img, (self.img_size, self.img_size))

        if self.train:
            if random.random() < self.hflip_p:
                img = TF.hflip(img)
            target = TF.to_tensor(img)
            inp = img
            if self.color_jitter:
                inp = transforms.ColorJitter(0.12, 0.12, 0.08, 0.04)(inp)
            x_in = TF.to_tensor(inp)
        else:
            target = TF.to_tensor(img)
            x_in = target.clone()

        if self.train and self.noise_std > 0:
            if random.random() < 0.85:
                noise = torch.randn_like(x_in) * self.noise_std
                x_in = (x_in + noise).clamp(0, 1)

        return x_in, target, path
