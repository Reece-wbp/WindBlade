# memae_detect 使用说明

面向「装好环境 → 训练 → 推理 → 评估」的最短路径说明。请在 **项目根目录 `blade`** 下执行下面的 `python -m ...` 命令。

---

## 1. 环境

- **Python**：建议 3.9 及以上。
- **依赖安装**（在 `blade` 目录）：

```bash
pip install -r memae_detect/requirements.txt
```

- **GPU**：有 NVIDIA 显卡时，可按 [PyTorch 官网](https://pytorch.org) 选择 CUDA 版本安装 `torch` / `torchvision`，再按需安装其余包。
- **可选**：导出热力图三联图或使用 `--extra_report` 保存 F1 曲线时，需要 **matplotlib**（未写入 `requirements.txt` 时可手动安装：`pip install matplotlib`）。

---

## 2. 数据准备（训练）

- 训练 **只用健康（正常）样本**：把所有正常叶片图像放在一个目录里。
- 默认训练数据目录为项目根下的 **`DATA`**；也可用 `--data_dir` 指定其它路径。
- 若图像在子文件夹里，训练时加上 **`--recursive`**。

---

## 3. 训练

在 `blade` 目录执行：

```bash
python -m memae_detect.train --epochs 80
```

常用参数示例：

| 参数 | 含义 |
|------|------|
| `--data_dir` | 健康图目录（默认 `DATA`） |
| `--recursive` | 递归扫描子目录 |
| `--out_dir` | 输出目录（默认 `memae_outputs`）：内含 `memae_best.pt`、`threshold.json` 等 |
| `--model` | `base` / `model1` / `model2`（结构变体） |
| `--amp` | CUDA 上可开混合精度（默认在 CUDA 上会启用 AMP，除非 `--no_amp`） |

训练结束后，记下 **`--out_dir`** 里的 **`memae_best.pt`** 和 **`threshold.json`**，推理时要与训练时的 **`--model`、`--feat_dim`、`--mem_size` 等一致**（阈值文件里会记录分数类型等信息）。

---

## 4. 推理（打分与判异常）

对某一文件夹内全部图像打分，并按阈值判定异常（默认读训练输出的 `threshold.json`）：

```bash
python -m memae_detect.infer --image_dir TEST --ckpt memae_outputs/memae_best.pt
```

常用参数：

| 参数 | 含义 |
|------|------|
| `--image_dir` | 待检测图像目录（必填） |
| `--recursive` | 递归扫描 |
| `--ckpt` | 权重路径 |
| `--threshold_json` | 阈值与元信息 JSON（默认 `memae_outputs/threshold.json`） |
| `--threshold` | 手动覆盖阈值（不传则用 JSON） |
| `--out_csv` | 导出 CSV（路径、分数、标签等） |

推理时会从权重文件里读取训练保存的 **`model` / `mem_size` / `feat_dim`** 等配置并搭建网络，一般 **无需** 再手动指定结构参数。

---

## 5. 评估

在 **`infer`** 阶段可做指标统计，任选其一或组合使用：

### 5.1 按文件名规则（快速演示）

开启 **`--eval_by_name`**：文件名（不含路径）里 **包含 `blade`（不区分大小写）视为正常**，否则视为异常。适合目录命名规则固定的测试集。

```bash
python -m memae_detect.infer --image_dir TEST --ckpt memae_outputs/memae_best.pt --eval_by_name
```

终端会打印 accuracy / precision / recall / F1 等。


### 5.2 异常列表文本

**`--anomaly_list`**：每行一张异常图的路径或文件名，`#` 开头为注释；未列出的样本视为 normal（与 `--gt_csv` 同时存在时以 **`gt_csv` 为准**）。

### 5.3 扩展报告与阈值分析

**`--extra_report`**：在有情境真值的前提下，会额外输出固定阈值、F1 最优阈值、精确率约束下的最大召回等，并尝试保存 **F1–阈值曲线图**（需 matplotlib）。

还可配合 **`--sweep_thresholds`**、**`--sweep_out_json`** 对多个阈值做检出数量统计。

---

## 6. 其它脚本（按需）

- **`memae_detect.resize_folder_to_512`**：批量把文件夹内图像缩放到 512。
- **`memae_detect.ranked_overlay_export`**：依赖 OpenCV，用于排序叠加导出等（见该脚本内说明）。

---

## 7. 常见问题

- **OOM**：训练或推理时把 **`--batch_size`** 调小（如 8）。
- **阈值不合适**：训练时可调 **`--threshold_percentile`**；推理可用 **`--threshold`** 覆盖或用 **`--extra_report`** / 扫描参数辅助选型。
