# KNN2 使用说明

**思路**：用 ImageNet 预训练 ViT 提取每个 patch 的特征，再用 FAISS kNN 比较测试图 patch 与「正常样本记忆库」的距离；**距离越大越异常**。本项目 **不做训练/微调**，只有 **建库 + 推理**。

下面按「装环境 → 准备数据 → 运行 → 评估」说明。

---

## 1. 环境

- **Python**：建议 3.10+（3.9 一般也可用）。
- **安装依赖**（在 `KNN2` 目录执行）：

```bash
cd d:\python_project\blade\KNN2
pip install -r requirements.txt
```

- **主要依赖**：PyTorch、torchvision、timm（ViT）、faiss-cpu（kNN）、OpenCV、matplotlib、Pillow、numpy。
- **GPU**：特征提取可走 CUDA；索引使用 **faiss-cpu**（在 CPU 上检索，安装简单）。
- **PyTorch CUDA 版**：可按 [PyTorch 官网](https://pytorch.org) 单独安装匹配的 `torch` / `torchvision`，再安装其余包。

---

## 2. 数据准备

- **正常样本目录**：尽量都是 **正常工况** 图像；混入缺陷图会污染记忆库、压低异常分数。
- **默认示例路径**（可按需改）：健康图放在例如 `KNN2/data/normal/`，测试图放在自定义目录。
- **格式**：`.jpg` / `.jpeg` / `.png` / `.bmp` / `.webp`。
- 脚本会把图像 **缩放为正方形** `image_size × image_size`（默认 512），**不保持原始宽高比**。

---

## 3. 运行方式概览

| 脚本 | 典型用途 |
|------|----------|
| `simple_knn.py` | 批量生成三联图（脚本内写死路径）；内含 argparse 的 `main()` 供 **单张** 命令行（见下文） |
| `KNN_V2.py` | 批量三联图 + **原始距离分** + 按文件名伪标签评估 + F1 扫描 + 精确率约束表 + F1 曲线图 |
| `simple_knn_v2.py` | 与 `KNN_V2` 类似，但评估时对分数做 **测试集全局 min-max 归一化** 后再扫阈值 |
| `ranked_overlay_export.py` | 按分数排序导出叠加图（见脚本顶部说明） |

---

## 4. 运行（建库 + 推理）

### 4.1 `simple_knn.py`（默认：脚本内批量）

直接运行会使用文件 **`if __name__ == "__main__"`** 里配置的 `normal_dir`、`test_dir`、`out_dir` 等（请改成你的路径）：

```bash
cd d:\python_project\blade\KNN2
python simple_knn.py
```

每张测试图输出 `{stem}_result.png`（原图 / 异常图 / 叠加图三联）。

**说明**：同文件中的 **`main()`** 实现了 argparse **单张**流程，但默认入口 **未调用** `main()`。若要用命令行指定单张图，可将文件末尾改为调用 `main()`，或在交互环境里自行调用 `main()`；单图示例参数如下（需在调用 `main()` 的前提下）：

```bash
python simple_knn.py --normal_dir data/normal --test data/test/test.jpg --image_size 512 --batch_size 8 --k 9 --out outputs_knn2/infer_preview.png
```

### 4.2 `KNN_V2.py`（批量 + 推荐用于评估）

修改脚本中部 **「在这里修改路径和参数」** 中的 `normal_dir`、`test_dir`、`out_dir`、`threshold`、`model_name`、`img_size`、`batch_size`、`k` 等，然后：

```bash
cd d:\python_project\blade\KNN2
python KNN_V2.py
```

流程：加载 ViT → 用正常集建 FAISS 索引 → 对测试目录逐张算 patch 距离热力图并保存三联图 → 用 **原始距离分（top 约 1% patch 均值）** 做阈值评估与扫描。

### 4.3 `simple_knn_v2.py`

同样修改脚本内路径后运行 `python simple_knn_v2.py`。与 `KNN_V2.py` 的差别主要在：**评估阶段对分数是否做全局归一化**（详见各自文件内注释与打印）。

---

## 5. 评估

### 5.1 伪标签（文件名规则，`KNN_V2.py` / `simple_knn_v2.py`）

与项目中 MemAE 推理脚本类似：**文件名（小写）中含 `blade` → 视为正常（label 0），否则视为缺陷（label 1）**。用于快速对比阈值与指标，**不是**真实工业标注。

### 5.2 固定阈值与 F1 最优阈值

运行 `KNN_V2.py` 或 `simple_knn_v2.py` 后，终端会打印：

- 使用你设定的 **`threshold`** 时的 Accuracy / Precision / Recall / F1；
- **阈值扫描**得到的 F1 最优阈值及对应混淆矩阵。

`KNN_V2.py` 还会在输出目录保存 **`f1_vs_threshold.png`**（原始分数尺度上的 F1–阈值曲线），并打印 **精确率约束下最大召回** 的多档结果（由 `precision_floor_*` 控制）。

### 5.3 图级分数说明（与热力图的关系）

- **热力图**：对 patch 级分数插值后 **单独 min–max**，便于可视化。
- **图级分数**（用于阈值）：对展平的 patch 分数取 **最高约 1%** 的均值，抑制噪声（`KNN_V2.py` / `simple_knn_v2.py` 与核心逻辑一致）。

### 5.4 `simple_knn.py` 批量模式

当前默认批量分支 **只保存可视化**，**不在终端打印**上述分类指标；需要定量评估时请用 **`KNN_V2.py`** 或 **`simple_knn_v2.py`**。

---

## 6. 其它脚本

- **`ranked_overlay_export.py`**：填写脚本内路径后 `python ranked_overlay_export.py`，按异常分数排序导出叠加图。

---

## 7. 常见问题

- **很慢 / 占内存**：记忆库大小 ≈ 正常图张数 × 每图 patch 数（512、patch16 时约 32×32=1024/图）。可先 **`--image_size 224`** 跑通，再加大；或减小健康集规模做试验。
- **热力图全红或全蓝**：域偏移（光照、相机、背景）、正常集混入缺陷、或 **`k`** 不合适；可用纯正常图自测、调整 **`k`**（如 5 / 9 / 15）。
- **Windows 路径**：目录或文件名含空格时用引号：`--test "D:\data\test\1.jpg"`。

