# 搜索组合 · Search grid

每个方法和数据集有五组配置。末列标明验证集胜出的数据集。LTC 的 `tau_offset` 加在每个数据集的单个初始阈值上。ImageNet-100、CIFAR-10、CIFAR-100 和 Pets 为 0.7，Food-101、Cars 和 CUB 为 0.6。

Each method has five candidates per dataset. The last column lists validation wins. LTC adds `tau_offset` to the dataset default of 0.7 for ImageNet-100, CIFAR-10, CIFAR-100 and Pets, or 0.6 for Food-101, Cars and CUB.

[210 validation scores](../results/search.csv) · [YAML](../configs/) · [训练指南](GUIDE.md) · [Training](GUIDE.en.md)

| Method | ID | Settings | Selected on |
|:---|---:|:---|:---|
| SMILE | 0 | `hash_bits=12, reg_weight=3, smooth_tau=1` | — |
| SMILE | 1 | `hash_bits=8, reg_weight=3, smooth_tau=1` | — |
| SMILE | 2 | `hash_bits=16, reg_weight=3, smooth_tau=1` | CUB |
| SMILE | 3 | `hash_bits=12, reg_weight=1, smooth_tau=1` | ImageNet-100, CIFAR-10, CIFAR-100, Cars |
| SMILE | 4 | `hash_bits=12, reg_weight=3, smooth_tau=0.5` | Food-101, Pets |
| PHE | 0 | `hash_bits=12, num_prototypes=10, alpha=0.1, beta=3` | CIFAR-100, Food-101 |
| PHE | 1 | `hash_bits=16, num_prototypes=10, alpha=0.1, beta=3` | Cars |
| PHE | 2 | `hash_bits=32, num_prototypes=10, alpha=0.1, beta=3` | — |
| PHE | 3 | `hash_bits=12, num_prototypes=5, alpha=0.1, beta=3` | ImageNet-100 |
| PHE | 4 | `hash_bits=12, num_prototypes=10, alpha=0.2, beta=3` | CIFAR-10, Pets, CUB |
| SynC† | 0 | `k=3` | — |
| SynC† | 1 | `k=1` | Food-101 |
| SynC† | 2 | `k=2` | CIFAR-100 |
| SynC† | 3 | `k=2.5` | ImageNet-100, CUB |
| SynC† | 4 | `k=4` | CIFAR-10, Pets, Cars |
| AGE | 0 | `threshold_beta=0.5, covariance_prior=2, pca_dim=42, window_size=20` | — |
| AGE | 1 | `threshold_beta=0.2, covariance_prior=2, pca_dim=42, window_size=20` | CIFAR-100, Pets, Cars |
| AGE | 2 | `threshold_beta=0.8, covariance_prior=2, pca_dim=42, window_size=20` | ImageNet-100 |
| AGE | 3 | `threshold_beta=0.5, covariance_prior=5, pca_dim=42, window_size=20` | Food-101, CUB |
| AGE | 4 | `threshold_beta=0.5, covariance_prior=2, pca_dim=42, window_size=32` | CIFAR-10 |
| LTC | 0 | `contrastive_weight=0.3, margin_weight=0.05, autotau_beta=0.001, tau_offset=0` | — |
| LTC | 1 | `contrastive_weight=0.7, margin_weight=0.05, autotau_beta=0.001, tau_offset=0` | — |
| LTC | 2 | `contrastive_weight=0.3, margin_weight=0.5, autotau_beta=0.001, tau_offset=0` | CIFAR-100 |
| LTC | 3 | `contrastive_weight=0.3, margin_weight=0.05, autotau_beta=0.01, tau_offset=0` | ImageNet-100, CIFAR-10, Food-101, Pets, Cars, CUB |
| LTC | 4 | `contrastive_weight=0.3, margin_weight=0.05, autotau_beta=0.001, tau_offset=-0.1` | — |
| TALON | 0 | `angular_margin=0.2, similarity_threshold=0.7, tta_batch_size=64` | — |
| TALON | 1 | `angular_margin=0.2, similarity_threshold=0.65, tta_batch_size=64` | — |
| TALON | 2 | `angular_margin=0.2, similarity_threshold=0.75, tta_batch_size=64` | CIFAR-10, CIFAR-100, Food-101, CUB |
| TALON | 3 | `angular_margin=0.1, similarity_threshold=0.7, tta_batch_size=64` | Pets |
| TALON | 4 | `angular_margin=0.2, similarity_threshold=0.7, tta_batch_size=128` | ImageNet-100, Cars |
