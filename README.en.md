<h1 align="center">Rethinking Evaluation Metrics<br>for On-the-Fly Category Discovery</h1>

<p align="center">
  Towards Faithful Benchmarking for On-the-Fly Category Discovery:<br>
  Semantic Preservation, Online Dynamics and Temporal Auditability
  <a href="https://aaai.org/conference/aaai/aaai-27/"><strong>【AAAI 2027】</strong></a>
</p>

<p align="center">
  <a href="README.md">简体中文</a> · <strong>English</strong><br>
  <a href="#interactive-demo">Demo</a> ·
  <a href="#leaderboard">Leaderboard</a> ·
  <a href="#byd-nev-ocd-2023">NEV</a> ·
  <a href="datasets/splits/">Splits</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/SEARCH.md">Search grid</a> ·
  <a href="docs/SOURCES.md">Sources & licenses</a>
</p>

<p align="center">
  <img src="https://image-bed-1331150746.cos.ap-beijing.myqcloud.com/20261214222032.png" width="880" alt="Paper overview comparing scoring protocols and illustrating how BYD-NEV-OCD-2023 was built.">
</p>

## News

- `2026-12-14`  We released the OCD-Benchmark [training](train.py) and [evaluation](evaluate.py) code.
- `2026-11-30`  Our paper was accepted at [AAAI 2027](https://aaai.org/conference/aaai/aaai-27/)!

## Interactive demo

**How can 26 dogs classified as cats earn credit?** In the [interactive guide](docs/index.html), select **26** in the Dog row and Cat column, then switch scoring rules to see which points earn credit.

[![Linked scatter plots and confusion matrices illustrate label permutations, routing errors and online trajectories with 120 samples.](docs/aauc.en.gif)](docs/index.html)

Each scene uses 120 synthetic samples. Download the [HTML file](docs/index.html), open it offline and select English.

## Leaderboard

**DINO ViT-B/16**　·　6 methods　·　7 datasets　·　3 seeds

> **Why retune?** With limited compute for the paper, we used the best settings reported by each method’s authors. Those settings may be suboptimal under AAUC. For each method and dataset, we evaluated [five configurations](docs/SEARCH.md) on RTX 3090 GPUs and tested the validation winner with three seeds.

Each cell shows the mean above ± sample standard deviation (%). We score every arrival and weight the seven datasets equally. [Validation scores](results/search.csv) · [Per-seed results](results/runs.csv)

### AAUC-H ↑

| Method | ImageNet-100 | CIFAR-10 | CIFAR-100 | Food-101 | Pets | Cars | CUB | Macro |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| AGE | 34.68<br><sub>± 1.18</sub> | 17.53<br><sub>± 0.74</sub> | 17.79<br><sub>± 1.01</sub> | 14.70<br><sub>± 1.36</sub> | 46.37<br><sub>± 3.49</sub> | 27.36<br><sub>± 0.04</sub> | 34.95<br><sub>± 1.23</sub> | **27.63**<br><sub>± 0.46</sub> |
| TALON | 30.97<br><sub>± 0.17</sub> | 13.01<br><sub>± 1.60</sub> | 10.84<br><sub>± 1.08</sub> | 6.33<br><sub>± 0.21</sub> | 34.67<br><sub>± 0.78</sub> | 24.23<br><sub>± 0.84</sub> | 28.54<br><sub>± 0.22</sub> | **21.23**<br><sub>± 0.29</sub> |
| LTC | 21.06<br><sub>± 0.74</sub> | 16.76<br><sub>± 2.74</sub> | 7.30<br><sub>± 2.03</sub> | 10.14<br><sub>± 0.61</sub> | 15.93<br><sub>± 7.97</sub> | 19.28<br><sub>± 1.16</sub> | 22.14<br><sub>± 1.04</sub> | **16.09**<br><sub>± 0.33</sub> |
| PHE | 2.83<br><sub>± 2.93</sub> | 17.00<br><sub>± 13.60</sub> | 21.65<br><sub>± 1.11</sub> | 8.21<br><sub>± 3.85</sub> | 22.89<br><sub>± 5.16</sub> | 13.66<br><sub>± 0.72</sub> | 19.52<br><sub>± 1.87</sub> | **15.11**<br><sub>± 3.46</sub> |
| SMILE | 12.78<br><sub>± 2.68</sub> | 6.82<br><sub>± 2.04</sub> | 10.54<br><sub>± 1.66</sub> | 10.85<br><sub>± 0.58</sub> | 15.53<br><sub>± 2.06</sub> | 17.99<br><sub>± 1.27</sub> | 20.45<br><sub>± 1.34</sub> | **13.57**<br><sub>± 1.02</sub> |
| SynC† | 38.00<br><sub>± 1.57</sub> | 25.18<br><sub>± 3.55</sub> | 24.07<br><sub>± 2.55</sub> | 22.93<br><sub>± 0.68</sub> | 48.59<br><sub>± 3.66</sub> | 16.82<br><sub>± 4.02</sub> | 13.02<br><sub>± 4.99</sub> | **26.94**<br><sub>± 0.46</sub> |

### AAUC-Avg ↑

| Method | ImageNet-100 | CIFAR-10 | CIFAR-100 | Food-101 | Pets | Cars | CUB | Macro |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| AGE | 34.64<br><sub>± 0.97</sub> | 21.07<br><sub>± 0.60</sub> | 44.56<br><sub>± 0.47</sub> | 19.44<br><sub>± 0.68</sub> | 45.72<br><sub>± 3.73</sub> | 28.44<br><sub>± 0.31</sub> | 33.99<br><sub>± 1.17</sub> | **32.55**<br><sub>± 0.40</sub> |
| TALON | 30.18<br><sub>± 0.15</sub> | 17.07<br><sub>± 0.99</sub> | 43.16<br><sub>± 0.41</sub> | 13.09<br><sub>± 0.05</sub> | 33.84<br><sub>± 0.75</sub> | 25.04<br><sub>± 0.64</sub> | 28.59<br><sub>± 0.13</sub> | **27.28**<br><sub>± 0.12</sub> |
| LTC | 26.02<br><sub>± 0.64</sub> | 19.93<br><sub>± 1.64</sub> | 39.88<br><sub>± 1.22</sub> | 17.11<br><sub>± 0.46</sub> | 19.20<br><sub>± 4.69</sub> | 22.74<br><sub>± 1.28</sub> | 24.35<br><sub>± 0.34</sub> | **24.18**<br><sub>± 0.17</sub> |
| PHE | 17.28<br><sub>± 0.51</sub> | 24.53<br><sub>± 12.74</sub> | 33.67<br><sub>± 3.26</sub> | 11.32<br><sub>± 0.56</sub> | 24.00<br><sub>± 4.32</sub> | 13.88<br><sub>± 0.05</sub> | 19.39<br><sub>± 1.51</sub> | **20.58**<br><sub>± 2.90</sub> |
| SMILE | 16.78<br><sub>± 1.52</sub> | 14.16<br><sub>± 0.90</sub> | 36.40<br><sub>± 2.16</sub> | 14.11<br><sub>± 0.58</sub> | 19.38<br><sub>± 1.35</sub> | 18.18<br><sub>± 1.16</sub> | 20.50<br><sub>± 1.42</sub> | **19.93**<br><sub>± 0.70</sub> |
| SynC† | 37.27<br><sub>± 1.16</sub> | 25.93<br><sub>± 2.40</sub> | 39.50<br><sub>± 1.83</sub> | 23.63<br><sub>± 0.80</sub> | 47.45<br><sub>± 3.52</sub> | 16.84<br><sub>± 3.46</sub> | 12.91<br><sub>± 4.88</sub> | **29.07**<br><sub>± 0.40</sub> |

† SynC uses external language priors, including our reconstructed Cars vectors. LTC is visual-only. We introduced a shared [online update cap](docs/GUIDE.en.md#evaluation) during testing.

## BYD-NEV-OCD-2023

[🤗 Hugging Face · zhbohan/OCD_Dataset](https://huggingface.co/datasets/zhbohan/OCD_Dataset) · [Vehicle classes](https://huggingface.co/datasets/zhbohan/OCD_Dataset/blob/main/nev/classes.csv) · [Download splits](https://huggingface.co/datasets/zhbohan/OCD_Dataset/resolve/main/splits/byd_nev.zip)

**NEV** tests fine-grained discovery of new energy vehicle models. A learner starts with 12 known models and must recognize them while discovering 12 more in a stream. NEV contains **3,600 exterior photos**, 150 per model. We report the seven-dataset leaderboard separately.

The support set contains 75 photos per known model, 900 in total. The other 900 known-model photos join 1,800 novel-model photos in the query stream. All three seeds use the same 2,700 queries in different orders.

<details>
<summary>Download NEV from Hugging Face (about 1.5 GiB)</summary>

Install `huggingface_hub`, then run the following commands from the repository root.

```bash
hf download zhbohan/OCD_Dataset --repo-type dataset --include '*nev*' --local-dir downloads/nev
for part in downloads/nev/archives/byd_nev/*.tar; do
  tar -xf "$part" -C downloads/nev
done
```

Images are in `downloads/nev/byd_nev/images/`. Open `final-1028.json` inside `downloads/nev/splits/byd_nev.zip` and follow `stream_sample_ids` in order. For each ID, `samples[id][0]` gives the image path relative to `downloads/nev/byd_nev/`.

</details>

## Dataset splits

**[📂 `datasets/splits/`](datasets/splits/)** contains one ZIP per dataset. All six methods share the same class split, support and query samples, and stream order. Each archive contains four manifests, as in [`cifar10.zip`](datasets/splits/cifar10.zip).

| Stage | Manifest | Sample pool |
|:---|:---|:---|
| Tuning | `validation-1028.json` | Intersection of the three final support sets |
| Final evaluation | `final-1027.json`, `final-1028.json`, `final-1029.json` | All original training samples outside the support set for that seed |

[`datasets/registry.py`](datasets/registry.py) reads the ZIP directly. Store images separately in [`datasets/<dataset>/`](docs/DATA.md#english).

<details>
<summary>Repository layout</summary>

- [`configs/`](configs/) defines training settings and search grids. [`scripts/`](scripts/) prepares data and launches training.
- [`models/`](models/) provides the DINO backbone, [`methods/`](methods/) implements the six methods, and [`engine/`](engine/) runs training and online inference.
- [`evaluation/`](evaluation/) computes metrics. [`results/`](results/) contains published validation and final results.

</details>

## Quick start

Requires Linux, Python 3.12, a CUDA GPU and `curl`. The first run creates an environment, prepares the data and trains **SMILE on CIFAR-10**.

```bash
bash scripts/train.sh --setup
```

Run **LTC on CUB-200** with all three seeds.

```bash
bash scripts/train.sh --method ltc --dataset cub200 --seed all
```

[Data setup](docs/DATA.md#english) · [Training and evaluation](docs/GUIDE.en.md) · [Sources and licenses](docs/SOURCES.md)
