# 训练指南

首次可直接在项目根目录运行 `bash scripts/train.sh --setup`。后续运行可去掉 `--setup`。如手动安装，可按下方命令操作。训练使用 Linux、Python 3.12、`curl` 和一张 CUDA 显卡，实验设备为 24 GB RTX 3090。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

默认运行 SMILE × CIFAR-10，种子 1028。脚本下载并校验缺失的数据和 DINO v1 权重，读取公开验证记录选出的 `smile_3`，用完整支持集训练 10 轮，再跑完整在线测试。重新执行同一命令可从最近完成的训练轮次恢复，已完成任务会跳过。

```bash
bash scripts/train.sh
```

切换方法、数据集或种子只需调整参数。以下命令分别运行 LTC 的三个种子、串行运行六种方法、在 CPU 上预览全部 126 个任务。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train.sh --method ltc --dataset cub200 --seed all
bash scripts/train.sh --method all --dataset cifar100 --seed 1028
bash scripts/train.sh --method all --dataset all --seed all --dry-run
```

- 方法可选 `smile`、`phe`、`sync`、`age`、`ltc`、`talon`。数据集可选 `imagenet100`、`cifar10`、`cifar100`、`food101`、`oxford_pets`、`stanford_cars`、`cub200`。
- **ImageNet-100 须先按 [100 个 WNID 和目录说明](DATA.md) 准备。** 其他六个数据集支持自动下载。文件就绪后加 `--offline` 即可离线运行。
- `outputs/` 保存配置、训练记录、checkpoint、逐样本预测和指标。使用 `--output` 指定其他目录。直接运行 `python leaderboard.py` 可在 CPU 上查看随仓库发布的结果。

### 重做搜索与复算指标

可选的搜索阶段固定种子 1028，仅在三个正式支持集的交集内构造伪新类任务。每 5 轮按验证 AAUC-H 评测，五组配置独立早停。默认训练直接复用[验证记录](../results/search.csv)。SynC 验证阶段不限制在线更新步数。

```bash
bash scripts/train.sh --method smile --dataset cifar10 --stage search
bash scripts/train.sh --method smile --dataset cifar10 --selection local --seed all
```

如果用脚本创建了环境，先运行 `source .venv/bin/activate`。用现有预测复算，无需重新推理。`--interval` 可改为 10 或 100，主榜取 1。生成本地榜时，未集齐三个种子的单元格显示 N/A。

```bash
python evaluate.py --run-dir outputs/final/cifar10/smile/smile_3/seed_1028 --interval 1
python leaderboard.py --results-dir outputs
```

## 评测协议

**评测口径**　已知类身份固定，新类按真实新类与预测新类的样本并集计分。每到一张图先记录预测，再更新模型。逐步积分后，AAUC-H 取已知类与新类 AAUC 的调和平均，AAUC-Avg 按两类实际样本占比加权。

**在线预算**　在实验中途加入，沿用原验证选出的配置和轮次。每条含 N 张图的正式流共允许最多 N 次在线梯度更新。SynC 若无法完成下一次重拟合，则继续预测和追加原型，跳过后续重拟合。CIFAR-100 的 1027、1028 和 Cars 的 1027 触及限制。CIFAR-100 三个种子均从首张图重新评测，未计入中止的原始流。其余合规的完整结果保留。该限制不覆盖离线训练、支持集初始化和验证。

SynC 是普通分类器重对齐版，不使用主动学习。每次重拟合消耗当前原型数乘以重拟合轮数个 SGD 步。TALON 每个缓冲批次更新一次，计入最后一个不足整批的缓冲区。其他四个方法没有在线梯度更新。该上限只统一正式测试中的更新步数，未统一总算力。



原创代码采用 [MIT 许可证](../LICENSE)。上游实现、数据、模型和语言向量的许可见[来源说明](SOURCES.md)。
