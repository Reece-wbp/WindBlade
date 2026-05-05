from __future__ import annotations

"""
健康叶片图训练 MemAE。默认数据目录为项目根目录下的 DATA 文件夹
（本机路径示例：D:\\python_project\\blade\\DATA）。

用法（在项目根目录 blade 下）:
  python -m memae_detect.train --epochs 80
  python -m memae_detect.train --model model1 --out_dir memae_outputs_m1
  python -m memae_detect.train --model model2 --out_dir memae_outputs_m2

是否在训练时加噪声：改本文件中的 TRAIN_NOISE_STD（0 为不加），或用 --noise_std 覆盖。
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parent.parent
# 健康样本目录（444 张等），默认即项目下 DATA（例如 D:\python_project\blade\DATA）
_DEFAULT_DATA_DIR = _ROOT / "DATA"

# ========== 在代码里改这里：训练是否加高斯噪声 ==========
# 0.0 = 不加噪声（仍有 ColorJitter）；约 0.06 = 默认强度。命令行仍可用 --noise_std 覆盖本值。
TRAIN_NOISE_STD = 0.06
# ========================================================
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from memae_detect.dataset import BladeMemAEDataset, list_images
from memae_detect.model import attention_entropy
from memae_detect.model_factory import build_memblade_model
from memae_detect.score import image_recon_score


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def recon_loss(pred: torch.Tensor, tgt: torch.Tensor, loss_type: str) -> torch.Tensor:
    if loss_type == "l1":
        return nn.functional.l1_loss(pred, tgt)
    if loss_type == "mse":
        return nn.functional.mse_loss(pred, tgt)
    raise ValueError(loss_type)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data_dir",
        type=str,
        default=str(_DEFAULT_DATA_DIR),
        help=f"仅含健康图像的目录（默认: {_DEFAULT_DATA_DIR}）",
    )
    ap.add_argument("--recursive", action="store_true", help="递归扫描子目录")
    ap.add_argument("--out_dir", type=str, default=str(_ROOT / "memae_outputs"), help="检查点与阈值输出")
    # 你的原图为 512x512：默认直接对齐（细裂纹/小洞更不容易被缩没）
    ap.add_argument("--img_size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=200)
    # 4060Ti 16GB 一般可从 16 起步；OOM 就降到 8
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--entropy_w", type=float, default=0.001, help="注意力熵正则权重（MemAE 常用项）")
    ap.add_argument("--loss", type=str, default="l1", choices=["l1", "mse"])
    ap.add_argument("--mem_size", type=int, default=64)
    ap.add_argument(
        "--model",
        type=str,
        default="base",
        choices=["base", "model1", "model2"],
        help="结构变体：base 原版 MemBladeAE；model1 更深 VGG；model2 256×256 skip 融合",
    )
    ap.add_argument("--feat_dim", type=int, default=128, help="瓶颈通道维（三种结构共用）")
    ap.add_argument("--val_ratio", type=float, default=0.12)
    ap.add_argument(
        "--noise_std",
        type=float,
        default=TRAIN_NOISE_STD,
        help=f"训练输入高斯噪声标准差；0 为关闭。默认取自本文件 TRAIN_NOISE_STD（当前 {TRAIN_NOISE_STD}）",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument(
        "--score_type",
        type=str,
        default="l1",
        choices=["l1", "mse", "feat_l2", "combo"],
        help="用于阈值估计/推理的一图分数：像素 l1/mse；feat_l2=瓶颈残差；combo=像素l1+feat_l2",
    )
    ap.add_argument(
        "--feat_w",
        type=float,
        default=1.0,
        help="score_type=feat_l2/combo 时，特征残差项权重（越大越偏向“离记忆库更远”判异常）",
    )
    # 对裂纹/小洞更友好的默认：用更大的 topk 和更低分位阈值
    ap.add_argument("--topk_ratio", type=float, default=0.05, help="聚合分数时取 topk 像素比例（1.0 为全图均值）")
    ap.add_argument("--threshold_percentile", type=float, default=70.0, help="在验证健康集上估计阈值（越低越偏检出率）")
    ap.add_argument("--amp", action="store_true", help="启用混合精度训练（CUDA 上更快更省显存）")
    ap.add_argument("--no_amp", action="store_true", help="禁用混合精度训练（用于排查数值问题）")
    args = ap.parse_args()

    seed_everything(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 默认在 CUDA 上开启 AMP；传 --no_amp 可关；也可显式用 --amp（仅用于可读性）
    use_amp = (device.type == "cuda") and (not args.no_amp)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    files = list_images(args.data_dir, recursive=args.recursive)
    if len(files) < 10:
        raise SystemExit(f"图像过少 ({len(files)})，请检查 --data_dir: {args.data_dir}")

    n = len(files)
    indices = list(range(n))
    random.shuffle(indices)
    n_val = max(1, int(n * args.val_ratio))
    val_idx = set(indices[:n_val])
    train_idx = [i for i in indices if i not in val_idx]

    train_ds = BladeMemAEDataset(
        [files[i] for i in train_idx],
        img_size=args.img_size,
        train=True,
        noise_std=float(args.noise_std),
    )
    val_ds = BladeMemAEDataset([files[i] for i in val_idx], img_size=args.img_size, train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = build_memblade_model(
        args.model, mem_size=args.mem_size, feat_dim=args.feat_dim, freeze_vgg=True
    ).to(device)
    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    best_val = float("inf")
    best_path = os.path.join(args.out_dir, "memae_best.pt")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        n_seen = 0
        for x_in, tgt, _ in train_loader:
            x_in = x_in.to(device)
            tgt = tgt.to(device)
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                recon, _, _, attn = model(x_in, return_extra=True)
                rloss = recon_loss(recon, tgt, args.loss)
                ent = attention_entropy(attn)
                loss = rloss + args.entropy_w * ent

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(opt)
            scaler.update()
            bs = x_in.size(0)
            total += loss.item() * bs
            n_seen += bs
        sched.step()

        model.eval()
        vsum = 0.0
        vcount = 0
        with torch.no_grad():
            for x_in, tgt, _ in val_loader:
                x_in = x_in.to(device)
                tgt = tgt.to(device)
                recon = model(x_in)
                vsum += recon_loss(recon, tgt, args.loss).item() * x_in.size(0)
                vcount += x_in.size(0)
        val_loss = vsum / max(1, vcount)
        print(f"epoch {epoch:03d}  train_loss~{total/max(1,n_seen):.5f}  val_recon={val_loss:.5f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model": model.state_dict(),
                    "args": vars(args),
                    "train_files": len(train_idx),
                    "val_files": len(val_idx),
                },
                best_path,
            )

    # 在验证集上估计分数分布与阈值
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    scores: list[float] = []
    with torch.no_grad():
        for x_in, tgt, _ in val_loader:
            x_in = x_in.to(device)
            tgt = tgt.to(device)
            if args.score_type in ("feat_l2", "combo"):
                recon, z, z_mem, _ = model(x_in, return_extra=True)
                s = image_recon_score(
                    recon,
                    tgt,
                    args.score_type,
                    args.topk_ratio,
                    z=z,
                    z_mem=z_mem,
                    feat_w=float(args.feat_w),
                )
            else:
                recon = model(x_in)
                s = image_recon_score(recon, tgt, args.score_type, args.topk_ratio)
            scores.extend(s.cpu().numpy().tolist())

    thr = float(np.percentile(scores, args.threshold_percentile))
    meta = {
        "threshold": thr,
        "score_type": args.score_type,
        "topk_ratio": args.topk_ratio,
        "feat_w": float(args.feat_w),
        "threshold_percentile": args.threshold_percentile,
        "val_scores_min": float(np.min(scores)),
        "val_scores_max": float(np.max(scores)),
        "val_scores_mean": float(np.mean(scores)),
        "n_val": len(scores),
        "checkpoint": os.path.basename(best_path),
    }
    with open(os.path.join(args.out_dir, "threshold.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"已保存: {best_path}")
    print(f"阈值 ({args.threshold_percentile}% 分位): {thr:.6f}  -> threshold.json")


if __name__ == "__main__":
    main()
