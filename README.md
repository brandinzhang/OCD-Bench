<h1 align="center">Rethinking Evaluation Metrics<br>for On-the-Fly Category Discovery</h1>

<p align="center">
  Towards Faithful Benchmarking for On-the-Fly Category Discovery:<br>
  Semantic Preservation, Online Dynamics and Temporal Auditability
  <a href="https://aaai.org/conference/aaai/aaai-27/"><strong>【AAAI 2027】</strong></a>
</p>

<p align="center">
  <strong>简体中文</strong> · <a href="README.en.md">English</a><br>
  <a href="#交互演示">交互演示</a> ·
  <a href="#排行榜">榜单</a> ·
  <a href="datasets/splits/">数据划分</a> ·
  <a href="#一键训练">一键训练</a> ·
  <a href="docs/SEARCH.md">调参</a> ·
  <a href="docs/SOURCES.md">许可</a>
</p>

<p align="center">
  <img src="https://image-bed-1331150746.cos.ap-beijing.myqcloud.com/20261214222032.png" width="880" alt="论文概览。左侧对比两种评分协议，右侧展示 BYD-NEV-OCD-2023 数据集的构建过程。">
</p>

## News

- `2026-12-25`  修正了符号上的歧义和typo (在arxiv v2版本加以说明和修正)。
- `2026-12-14`  开源[训练代码](train.py)和[评测代码](evaluate.py)。
- `2026-11-30`  论文被 [AAAI 2027](https://aaai.org/conference/aaai/aaai-27/) 接收！

## 交互演示

**把 26 只狗都认成猫，为什么还得分？** 在[交互页](docs/index.html)点选“狗”行、“猫”列的 **26**，切换评分规则，观察哪些点还能得分。

[![120 个彩色样本与混淆矩阵联动，演示标签置换、跨界错误和在线轨迹。](docs/aauc.zh.gif)](docs/index.html)

每幕使用 120 个模拟样本。下载 [HTML 文件](docs/index.html) 后可离线打开。

## 排行榜

**DINO ViT-B/16**　·　6 种方法　·　7 个数据集　·　3 个随机种子

> **为什么重新调参？** 受算力限制，论文实验沿用了各方法原论文报告的最优配置。改用 AAUC 后，原配置未必最优。本榜单在多张 RTX 3090 上为每种方法、每个数据集验证了 [5 组配置](docs/SEARCH.md)，再用验证集选出的配置跑 3 个种子。

每格上方为均值，下方为 ± 样本标准差（%）。逐样本计分，七个数据集等权平均。[验证记录](results/search.csv) · [逐种子结果](results/runs.csv)

### AAUC-H ↑

| 方法 | ImageNet-100 | CIFAR-10 | CIFAR-100 | Food-101 | Pets | Cars | CUB | 宏平均 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| AGE | 34.68<br><sub>± 1.18</sub> | 17.53<br><sub>± 0.74</sub> | 17.79<br><sub>± 1.01</sub> | 14.70<br><sub>± 1.36</sub> | 46.37<br><sub>± 3.49</sub> | 27.36<br><sub>± 0.04</sub> | 34.95<br><sub>± 1.23</sub> | **27.63**<br><sub>± 0.46</sub> |
| TALON | 30.97<br><sub>± 0.17</sub> | 13.01<br><sub>± 1.60</sub> | 10.84<br><sub>± 1.08</sub> | 6.33<br><sub>± 0.21</sub> | 34.67<br><sub>± 0.78</sub> | 24.23<br><sub>± 0.84</sub> | 28.54<br><sub>± 0.22</sub> | **21.23**<br><sub>± 0.29</sub> |
| LTC | 21.06<br><sub>± 0.74</sub> | 16.76<br><sub>± 2.74</sub> | 7.30<br><sub>± 2.03</sub> | 10.14<br><sub>± 0.61</sub> | 15.93<br><sub>± 7.97</sub> | 19.28<br><sub>± 1.16</sub> | 22.14<br><sub>± 1.04</sub> | **16.09**<br><sub>± 0.33</sub> |
| PHE | 2.83<br><sub>± 2.93</sub> | 17.00<br><sub>± 13.60</sub> | 21.65<br><sub>± 1.11</sub> | 8.21<br><sub>± 3.85</sub> | 22.89<br><sub>± 5.16</sub> | 13.66<br><sub>± 0.72</sub> | 19.52<br><sub>± 1.87</sub> | **15.11**<br><sub>± 3.46</sub> |
| SMILE | 12.78<br><sub>± 2.68</sub> | 6.82<br><sub>± 2.04</sub> | 10.54<br><sub>± 1.66</sub> | 10.85<br><sub>± 0.58</sub> | 15.53<br><sub>± 2.06</sub> | 17.99<br><sub>± 1.27</sub> | 20.45<br><sub>± 1.34</sub> | **13.57**<br><sub>± 1.02</sub> |
| SynC† | 38.00<br><sub>± 1.57</sub> | 25.18<br><sub>± 3.55</sub> | 24.07<br><sub>± 2.55</sub> | 22.93<br><sub>± 0.68</sub> | 48.59<br><sub>± 3.66</sub> | 16.82<br><sub>± 4.02</sub> | 13.02<br><sub>± 4.99</sub> | **26.94**<br><sub>± 0.46</sub> |

### AAUC-Avg ↑

| 方法 | ImageNet-100 | CIFAR-10 | CIFAR-100 | Food-101 | Pets | Cars | CUB | 宏平均 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| AGE | 34.64<br><sub>± 0.97</sub> | 21.07<br><sub>± 0.60</sub> | 44.56<br><sub>± 0.47</sub> | 19.44<br><sub>± 0.68</sub> | 45.72<br><sub>± 3.73</sub> | 28.44<br><sub>± 0.31</sub> | 33.99<br><sub>± 1.17</sub> | **32.55**<br><sub>± 0.40</sub> |
| TALON | 30.18<br><sub>± 0.15</sub> | 17.07<br><sub>± 0.99</sub> | 43.16<br><sub>± 0.41</sub> | 13.09<br><sub>± 0.05</sub> | 33.84<br><sub>± 0.75</sub> | 25.04<br><sub>± 0.64</sub> | 28.59<br><sub>± 0.13</sub> | **27.28**<br><sub>± 0.12</sub> |
| LTC | 26.02<br><sub>± 0.64</sub> | 19.93<br><sub>± 1.64</sub> | 39.88<br><sub>± 1.22</sub> | 17.11<br><sub>± 0.46</sub> | 19.20<br><sub>± 4.69</sub> | 22.74<br><sub>± 1.28</sub> | 24.35<br><sub>± 0.34</sub> | **24.18**<br><sub>± 0.17</sub> |
| PHE | 17.28<br><sub>± 0.51</sub> | 24.53<br><sub>± 12.74</sub> | 33.67<br><sub>± 3.26</sub> | 11.32<br><sub>± 0.56</sub> | 24.00<br><sub>± 4.32</sub> | 13.88<br><sub>± 0.05</sub> | 19.39<br><sub>± 1.51</sub> | **20.58**<br><sub>± 2.90</sub> |
| SMILE | 16.78<br><sub>± 1.52</sub> | 14.16<br><sub>± 0.90</sub> | 36.40<br><sub>± 2.16</sub> | 14.11<br><sub>± 0.58</sub> | 19.38<br><sub>± 1.35</sub> | 18.18<br><sub>± 1.16</sub> | 20.50<br><sub>± 1.42</sub> | **19.93**<br><sub>± 0.70</sub> |
| SynC† | 37.27<br><sub>± 1.16</sub> | 25.93<br><sub>± 2.40</sub> | 39.50<br><sub>± 1.83</sub> | 23.63<br><sub>± 0.80</sub> | 47.45<br><sub>± 3.52</sub> | 16.84<br><sub>± 3.46</sub> | 12.91<br><sub>± 4.88</sub> | **29.07**<br><sub>± 0.40</sub> |

† SynC 使用外部语言先验，Cars 向量由我们重建。LTC 仅用视觉。正式测试中途统一加入[在线更新上限](docs/GUIDE.md#评测协议)。

## BYD-NEV-OCD-2023

[🤗 Hugging Face · zhbohan/OCD_Dataset](https://huggingface.co/datasets/zhbohan/OCD_Dataset) · [车型表](https://huggingface.co/datasets/zhbohan/OCD_Dataset/blob/main/nev/classes.csv) · [下载划分](https://huggingface.co/datasets/zhbohan/OCD_Dataset/resolve/main/splits/byd_nev.zip)

**NEV** 用于细粒度新能源汽车类别发现。模型先学习 12 款已知车型，再从连续到达的图片中识别已知车型、发现另外 12 款新车型。数据集共 **3,600 张外观图**，每款 150 张，独立于上方七个数据集的主榜。

每款已知车型取 75 张图组成 900 张支持集。其余 900 张已知类图片与 1,800 张新类图片组成查询流。三个种子使用相同的 2,700 张查询图片，只改变到达顺序。

<details>
<summary>从 Hugging Face 下载 NEV（约 1.5 GiB）</summary>

安装 `huggingface_hub` 后，在仓库根目录运行以下命令。

```bash
hf download zhbohan/OCD_Dataset --repo-type dataset --include '*nev*' --local-dir downloads/nev
for part in downloads/nev/archives/byd_nev/*.tar; do
  tar -xf "$part" -C downloads/nev
done
```

图片位于 `downloads/nev/byd_nev/images/`。读取 `downloads/nev/splits/byd_nev.zip` 内的 `final-1028.json`，按 `stream_sample_ids` 顺序取样。每个 ID 对应的 `samples[id][0]` 是相对于 `downloads/nev/byd_nev/` 的图片路径。

</details>

## 数据划分

**[📂 `datasets/splits/`](datasets/splits/)** 中每个数据集有一个 ZIP，六种方法共用相同的类别划分、支持集、查询集和到达顺序。以 [`cifar10.zip`](datasets/splits/cifar10.zip) 为例，每个压缩包包含四份清单。

| 用途 | 清单 | 样本来源 |
|:---|:---|:---|
| 调参 | `validation-1028.json` | 只从三个正式支持集的交集中取样 |
| 正式评测 | `final-1027.json`、`final-1028.json`、`final-1029.json` | 各种子从原始训练池中扣除支持集，其余样本全部进入查询流 |

[`datasets/registry.py`](datasets/registry.py) 直接读取 ZIP，无需解压。原图另放在 [`datasets/<数据集名>/`](docs/DATA.md)。

<details>
<summary>项目目录</summary>

- [`configs/`](configs/) 定义训练参数和搜索组合，[`scripts/`](scripts/) 提供数据准备与训练入口。
- [`models/`](models/) 提供 DINO 骨干，[`methods/`](methods/) 实现六种方法，[`engine/`](engine/) 负责训练和在线推理。
- [`evaluation/`](evaluation/) 计算指标，[`results/`](results/) 保存已发布的验证和正式结果。

</details>

## 一键训练

需要 Linux、Python 3.12、CUDA 显卡和 `curl`。首次运行会创建环境、准备数据，并训练 **SMILE × CIFAR-10**。

```bash
bash scripts/train.sh --setup
```

以下命令在 **CUB-200** 上运行 **LTC** 的三个种子。

```bash
bash scripts/train.sh --method ltc --dataset cub200 --seed all
```

[数据准备](docs/DATA.md) · [训练与评测指南](docs/GUIDE.md) · [代码来源与许可](docs/SOURCES.md)


### 勘误与评测说明

- 感谢大家的宝贵建议！原论文图 2 中的 AAUC-H 和 AAUC-Avg 应分别标注为 Union-H 和 Union-Avg。图中曲线展示的是各测试流前缀上的性能。该标注错误已在 arXiv 修订版中更正，所有实验数值保持不变。
- 相较于原论文，本仓库进一步完善了多种子实验与超参数搜索，并采用 RTX 3090 进行实验，以更好地对齐现有 OCD 方法的实验环境。此外，我们统一并公开了数据划分与测试流顺序。若您认可我们的工作并希望在后续研究中使用本基准，建议以本仓库发布的评测配置与实验结果为准。
