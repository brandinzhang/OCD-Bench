# Training guide

[简体中文](GUIDE.md) · [Data](DATA.md#english) · [Search grid](SEARCH.md)

From the repository root, `bash scripts/train.sh --setup` creates a local Python environment, installs the dependencies, prepares the files and runs SMILE on CIFAR-10. Omit `--setup` for subsequent runs. Training requires Linux, Python 3.12, curl and a CUDA GPU. We used 24 GB RTX 3090 cards. For manual installation use the following commands.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

```bash
bash scripts/train.sh
```

The default seed is 1028. The launcher downloads the data and DINO v1 weights as needed, trains `smile_3` on full support for the selected 10 epochs, then evaluates the entire online stream. Rerun the same command to resume from the last completed epoch or skip finished work. Use `--offline` for previously downloaded inputs. Prepare ImageNet-100 separately with the [specified WNIDs](DATA.md#english).

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train.sh --method ltc --dataset cub200 --seed all
bash scripts/train.sh --method all --dataset cifar100 --seed 1028
bash scripts/train.sh --method all --dataset all --seed all --dry-run
```

Choose `smile`, `phe`, `sync`, `age`, `ltc` or `talon` and one of `imagenet100`, `cifar10`, `cifar100`, `food101`, `oxford_pets`, `stanford_cars`, `cub200`. The launcher runs jobs sequentially on one device. Results under `outputs/` include checkpoints, TensorBoard logs, the configuration, predictions and metrics. Use `--output` for another directory.

## Optional validation search

Final runs use [published validation selections](../results/search.csv) by default. Search uses seed 1028 and pseudo-novel tasks from the intersection of the three support sets. Each candidate has its own early stopping state and is evaluated every five epochs on validation AAUC-H. SynC validation has no online update cap.

```bash
bash scripts/train.sh --method smile --dataset cifar10 --stage search
bash scripts/train.sh --method smile --dataset cifar10 --selection local --seed all
```

## Evaluation

Activate the environment with `source .venv/bin/activate`. Recompute the metrics from committed predictions without model inference. Prefix intervals of 1, 10 and 100 are supported. The published track uses 1. Local results require all three seeds. Use `python leaderboard.py --lang en` to display the published tables on CPU.

```bash
python evaluate.py --run-dir outputs/final/cifar10/smile/smile_3/seed_1028 --interval 1
python leaderboard.py --results-dir outputs
```

Known IDs retain their meaning. Novel scoring uses the union of true and predicted novel samples. Each prediction is committed before the update. AAUC-H takes the harmonic mean of old and new areas. AAUC-Avg weights the same areas by true sample proportions.

We added an online optimizer-step budget during final testing. Each stream of N images permits N total online gradient steps. Original validation winners and training horizons were locked. The cap excludes training, support initialization and validation. It does not equalize total compute. SynC performs whole refits at a cost of one step per prototype per replay epoch. If the next fit exceeds the remaining budget, it keeps issuing predictions and appending prototypes without further refits. This affected CIFAR-100 seeds 1027 and 1028 and Cars seed 1027. All three CIFAR-100 SynC streams were reevaluated from step one. The interrupted unrestricted stream was excluded. Other compliant streams were reused. No active learning was used. TALON takes one step per buffer including the final partial one. The other four methods use no online gradient steps.

## Citation and license

```bibtex
@unpublished{ocdbenchmark2027,
  title = {Towards Faithful Benchmarking for On-the-Fly Category Discovery: Semantic Preservation, Online Dynamics and Temporal Auditability},
  year = {2027},
  note = {AAAI 2027 manuscript}
}
```

The original code is released under the [MIT license](../LICENSE). See [sources and terms](SOURCES.md) for third-party assets.
