# 数据准备 · Data preparation

[English](#english)

代码仓库随附 7 个数据集的 [28 份固定划分](../datasets/splits/)。每个 ZIP 含种子 1028 的验证清单与种子 1027、1028、1029 的正式清单，加载器直接读 ZIP。文件及清单内容均使用 SHA-256 校验。原图需按相应来源的使用条款获取。

```bash
# 仅验证划分，无须图像 / Check all manifests without images
python scripts/prepare_data.py --dataset all --splits-only

# 下载并验证一个数据集 / Download one public dataset and verify it
python scripts/prepare_data.py --dataset cifar10 --download

# 离线检查 / Check an existing dataset offline
python scripts/prepare_data.py --dataset imagenet100
```

除 ImageNet-100 外均可加 `--download`。脚本使用 `curl` 续传，按 SHA-256 核对归档，只从中安装清单所需的训练池文件。CIFAR 主站较慢时自动尝试 [BCE 镜像](https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz)，两者使用相同校验值。归档可预先放到对应数据集目录，沿用[原文件名](../scripts/prepare_data.py)。已有文件保留。若磁盘空间有限，可将下表中整个数据集目录软链接到其他磁盘。检查命令遍历文件路径、校验 CIFAR 批次并试读一张支持集图片，普通图像文件按路径及非空大小检查。

正式阶段从原生训练池中扣除支持集，余下图像按清单给定的顺序到达。验证阶段只使用三个正式支持集的交集。下表中数量为每个正式种子的样本数。只需表中训练池，无需额外下载官方测试集或重新生成标签。

## 目录和来源 · Layout and sources

| 数据集 · Dataset | 相对于项目根目录 · Path relative to repository | 已知 / 新类 · Known / novel | 支持 / 查询 · Support / query |
|---|---|---:|---:|
| [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) | `datasets/cifar10/cifar-10-batches-py/data_batch_{1…5}` | 5 / 5 | 12,500 / 37,500 |
| [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) | `datasets/cifar100/cifar-100-python/train` | 80 / 20 | 20,000 / 30,000 |
| [ImageNet-100 v8](https://www.kaggle.com/datasets/ambityga/imagenet100/versions/8) | `datasets/imagenet100/train/<WNID>/*.JPEG` | 50 / 50 | 32,500 / 97,500 |
| [CUB-200-2011](https://data.caltech.edu/records/65de6-vp158) | `datasets/cub200/CUB_200_2011/images/<class>/*.jpg` | 100 / 100 | 1,498 / 4,496 |
| [Stanford Cars](https://data.ciirc.cvut.cz/public/projects/2023FocalPosePP/StanfordCars/) | `datasets/stanford_cars/cars_train/*.jpg` | 98 / 98 | 2,000 / 6,144 |
| [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) | `datasets/oxford_pets/images/*.jpg` | 19 / 18 | 942 / 2,738 |
| [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) | `datasets/food101/food-101/images/<class>/*.jpg` | 51 / 50 | 19,125 / 56,625 |

**ImageNet-100** 使用 `ambityga/imagenet100` 第 8 版。将各训练分片内的 WNID 子目录合并到 `datasets/imagenet100/train/` 下，保留文件名与大小写。核对 [100 个 WNID](../datasets/splits/imagenet100-wnids.txt)，每类应有 1,300 张训练图。不同版本的 ImageNet-100 类别组合可能不同。

## English

Each of the [seven archives](../datasets/splits/) contains one support-only validation manifest (seed 1028) and three final manifests (seeds 1027–1029). The loader checks the SHA-256 hashes of the file and manifest contents directly from the ZIP. Images must be obtained separately under the terms of their sources.

Use the commands at the top. For every dataset except ImageNet-100, `--download` resumes via `curl`, verifies the archive hash and installs only the training-pool files listed in the manifests. If the CIFAR server is slow, the downloader tries a BCE mirror using the same pinned digest. Existing files are preserved. To use an offline archive, place it in the dataset directory with its [original filename](../scripts/prepare_data.py). The checker verifies nonempty image files, checks CIFAR batch digests and opens one support image. Dataset directories can be symlinked to external storage.

The table lists counts per final seed. Each query stream follows the stored order of the native training pool minus support. Validation draws only from the intersection of all three final support sets. Labels and stream order are supplied with the splits. The native test sets are unused.

**ImageNet-100** requires version 8 of `ambityga/imagenet100`. Merge the WNID directories from its training shards under `datasets/imagenet100/train/`. Preserve filenames and case. Match the [exact 100 WNIDs](../datasets/splits/imagenet100-wnids.txt) with 1,300 training images per class. Other ImageNet-100 subsets may have different classes.
