# MPDC: Multi-Path Drift Compensation

Code for **MPDC**, a drift-compensation method for class-incremental learning with pre-trained Vision Transformers.
It is built on [SLDC](https://github.com/raoxuan98-hash/sldc): the backbone is fine-tuned with LoRA and feature
distillation (KD), and every class is stored as a Gaussian (mean, covariance). No old images are kept.
MPDC changes how these Gaussians are moved to the current feature space before classifier alignment (CA).

## Method

Take an old class `c` learned at task `s`. Its statistics are stored once, under the snapshot `θ_s`. At task `t` they
are estimated along every path

```
θ_s ──edge──▶ θ_k ──step──▶ θ_k+1 ──step──▶ … ──step──▶ θ_t        k = s+1, …, t
```

- `k = s+1` is the pure chain of step maps.
- `k = t` is the direct edge from `θ_s` to `θ_t`.

Each map is a ridge regression towards the identity with an unpenalised intercept, `y = x + xB + b`, with penalty
`γ‖B‖²`. It is fitted on the current task's images, using their features under both snapshots. A Gaussian is moved by:

```
μ ← μ(I + B) + b
Σ ← (I + B)ᵀ Σ (I + B) + εI        ε = 1e-2
```

CA then samples old class `c` from the **uniform mixture of its `t − s` path Gaussians**. New classes use their own
statistics. Each path is updated incrementally: the paths from task `t−1` go through the step map `t−1 → t`, and the
edge `s → t` adds one new path. So task `t` fits `t` maps and stores only the LoRA weights of earlier tasks.

The whole method is in [`models/mpdc.py`](models/mpdc.py). [`models/sldc.py`](models/sldc.py) calls it with three
hooks: `start_task`, `process_task` and `evaluate`.

## Repository layout

```
main.py                  entry point (arguments)
trainer.py               runs the seeds, logging
models/sldc.py           SLDC learner: LoRA + KD training, SLDC compensation, MPDC hooks
models/sldc_modules.py   SLDC statistics, drift compensators, classifier alignment
models/mpdc.py           MPDC
convs/, utils/           ViT-B/16 with LoRA, data loading (from SLDC / PILOT)
scripts/                 dataset split helpers
```

## Setup

Tested with Python 3.10, PyTorch 2.7.1 (CUDA 12.8) and one 24 GB GPU. One run uses about 12 GB of GPU memory and
about 10 GB of RAM.

```bash
conda create -n mpdc python=3.10 -y
conda activate mpdc
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### Pre-trained backbones

| `--convnet_type` | Backbone | Weights |
|---|---|---|
| `vit-b-p16-lora` (default) | ViT-B/16, supervised ImageNet-21K | downloaded automatically by `timm` on first use |
| `vit-b-p16-lora-mocov3` | ViT-B/16, MoCo-v3 (300 epochs) | put the checkpoint at `./mocov3-vit-base-300ep.pth` (a dict with key `model`, the file used by SLDC) |

### Datasets

Place the datasets under `./data` (ImageFolder layout, one folder per class):

```
data/
  cub_200/{train,val}/     CUB-200-2011, official split (5,994 / 5,794)
  cars196/{train,val}/     Stanford Cars, official split (8,144 / 8,041)
  imagenet-r/{train,val}/  ImageNet-R, 80 / 20 split of PILOT
  cifar-100-python/        CIFAR-100, downloaded automatically
```

To build these splits:

- **CUB:** `python scripts/make_official_cub_split.py <CUB_200_2011 dir> <image root> data/cub_200` creates the
  official split as symlinks.
- **Cars:** `scripts/split_car.py` builds the Cars folders from the original annotation list.

**Gaussian cache.** On the first run, `cached_Gaussian_samples.pt` (50,000 × 768 standard normal samples) is created
in the working directory. Every later run reuses it, and both SLDC and MPDC draw their CA samples from it. Creating it
uses the global random generator. Keep the file to get the same numbers across runs.

## Running

The main setting is ViT-B/16 Sup-21K with KD and 10 tasks, run with seeds 1993, 1996 and 1997.

`--smart_defaults` sets the classes per task, the epochs and the MPDC ridge strength for each dataset:

| Dataset | `--dataset` | Classes / task | Epochs | `--mpdc_gamma` |
|---|---|---|---|---|
| CUB-200 | `cub200_224` | 20 | 15 | 1 |
| Stanford Cars | `cars196_224` | 20 | 15 | 1 |
| ImageNet-R | `imagenet-r` | 20 | 10 | 0.1 |
| CIFAR-100 | `cifar100_224` | 10 | 5 | 1 |

One dataset, one seed:

```bash
python main.py --dataset cub200_224 --smart_defaults --mpdc --mpdc_extra_ca --seed 1993 \
    --out_dir results/cub200_224 --save_ckpt ckpt/cub200_224
```

All four datasets, three seeds (`--seed` takes several values and runs them one after another):

```bash
for ds in cub200_224 cars196_224 imagenet-r cifar100_224; do
  python main.py --dataset $ds --smart_defaults --mpdc --mpdc_extra_ca --seed 1993 1996 1997 \
      --out_dir results/$ds --save_ckpt ckpt/$ds
done
```

For the MoCo-v3 backbone, add `--convnet_type vit-b-p16-lora-mocov3`. For the run without KD, add
`--gamma_kd 0 --gamma_norm 0`.

### Main options

| Option | Default | Meaning |
|---|---|---|
| `--mpdc` | off | enable MPDC (without it the code runs plain SLDC) |
| `--mpdc_gamma` | see the table above | ridge strength `γ` of every map |
| `--mpdc_extra_ca` | off | at the last task, also run CA with 4 more seeds |
| `--gamma_kd`, `--gamma_norm` | 1.0, 0.1 | weights of the feature KD and norm losses |
| `--out_dir` | none | write `seed<s>/task<t>.json` with the accuracies after each task |
| `--save_ckpt` | none | save the LoRA weights and the classifier after each task |
| `--replay_ckpt` | none | load the weights saved by `--save_ckpt` instead of training (gives the same augmented batches, so the same statistics) |
| `--log_root` | `sldc_0624_logs_null` | log directory |

`--replay_ckpt` re-runs the compensation on a finished training run. It skips the training cost (about 1 h per run
on CUB) and gives the same features:

```bash
python main.py --dataset cub200_224 --smart_defaults --mpdc --seed 1993 --replay_ckpt ckpt/cub200_224
```

## Outputs and metrics

Each task writes `<out_dir>/seed<s>/task<t>.json` with the test accuracy (%) on all classes seen so far:

| Key | Classifier |
|---|---|
| `mpdc` | MPDC (at task 0 nothing is compensated, so it equals `sldc_none`) |
| `mpdc@71` … `mpdc@74` | MPDC with the extra CA seeds (last task, `--mpdc_extra_ca`) |
| `sldc_none` | no compensation |
| `sldc_beta1` | SLDC β₁ (linear) |
| `sldc_beta2` | SLDC β₂ (weakly nonlinear) |

At the end of a run the log prints:

- **Last:** accuracy after the final task, averaged over the CA seeds that were run.
- **Avg:** mean of the `mpdc` accuracy over the 10 tasks.

The paper reports each metric as the mean ± standard deviation over the three seeds.

## Results

ViT-B/16, KD, 10 tasks, mean ± std over seeds 1993 / 1996 / 1997. Last is averaged over the 5 CA seeds.

| Backbone | Method | CUB | Cars | IN-R | CIFAR | Mean |
|---|---|---|---|---|---|---|
| Sup-21K | SLDC β₂ | 86.32 ± 0.62 | 80.16 ± 0.15 | 79.56 ± 0.19 | 91.32 ± 0.30 | 84.34 |
| Sup-21K | **MPDC** | **88.10 ± 0.44** | **81.47 ± 0.17** | **80.53 ± 0.19** | **91.92 ± 0.11** | **85.51** |
| MoCo-v3 | SLDC β₂ | 81.81 ± 0.28 | 80.10 ± 0.28 | 72.74 ± 0.20 | 85.41 ± 0.18 | 80.02 |
| MoCo-v3 | **MPDC** | **82.50 ± 0.39** | **80.78 ± 0.20** | **73.21 ± 0.06** | **86.32 ± 0.08** | **80.70** |

## Acknowledgement

This code builds on [SLDC](https://github.com/raoxuan98-hash/sldc) ("Compensating Distribution Drifts in Continual
Learning with Pre-trained Vision Transformers") and [PILOT](https://github.com/sun-hailong/LAMDA-PILOT).
