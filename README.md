# Optimizers for imbalanced learning — experiments

Seven scripts cover the four experimental families. 
All repeated neural-network experiments use seeds **40, 41, 42**; 
GPT-2 comparison uses **43 only**. 
Linear regression is deterministic.

## Pipeline

Duration means the training budget **per run**. Runs execute sequentially within each script.

| Script | Task | Default duration | Runs |
|---|---|---|---|
| `linear_regression.py` | Superconductor + YearPredictionMSD: GD/sign-descent entry times, fits and paired comparisons | Up to 100,000 full-gradient updates per trajectory; stops at observed entry | **720 trajectories:** 2 datasets × 5 PCA fractions × 4 minority sizes × 3 D values × 3 LR factors × 2 methods |
| `cifar10_training.py` | CIFAR-10 / ResNet-10: loss and minority/majority accuracy | 200 epochs | **45:** 3 optimizers × 5 LRs × 3 seeds |
| `cifar10_geometry.py` | CIFAR-10 / ResNet-10: raw-gradient support/rank diagnostics | 50 epochs | **9:** 3 optimizers at base LRs × 3 seeds |
| `covertype_training.py` | Covertype / FT-Transformer: loss and minority/majority accuracy | 50 epochs | **45:** 3 optimizers × 5 LRs × 3 seeds |
| `covertype_geometry.py` | Covertype / FT-Transformer: support/rank snapshots and running-factor plots | 50 epochs | **9:** 3 optimizers at base LRs × 3 seeds |
| `gpt2_comparison.py` | WikiText-103 / SmallGPT2: AdamW, SGD and Muon from scratch | 2,000 optimizer updates | **3:** 3 optimizers, seed 43 |
| `gpt2_sgd_random.py` | WikiText-103 / SmallGPT2: additional SGD runs from scratch | 200 optimizer updates | **6:** LRs 0.01 and 0.04 × seeds 40,41,42 |

### How to run a script

Extract the ZIP, open a terminal and enter the extracted `imbalance_experiments` folder. Install once in a Python 3.12 virtual environment:

```bash
cd imbalance_experiments
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# Keep modern torch: rtdl's original API has legacy dependency constraints.
python -m pip install --no-deps rtdl==0.0.13
```

These dependency ranges are not a validated lockfile. Use a compatible PyTorch/torchvision pair. CUDA is used if available; otherwise CPU. Dataset downloads require internet access on the first run. The full Covertype, CIFAR and language experiments have not been executed in the build environment.

Run one script using its defaults:

```bash
python covertype_training.py
```

Or specify the duration explicitly:

```bash
python linear_regression.py --epochs 100000
python cifar10_training.py --epochs 200
python cifar10_geometry.py --epochs 50
python covertype_training.py --epochs 50
python covertype_geometry.py --epochs 50
python gpt2_comparison.py --steps 2000
python gpt2_sgd_random.py --steps 200
```

All optimizer/LR/seed combinations listed in the table run automatically. Dataset, model, batch size, optimizer hyperparameters and seeds are fixed; they are not command-line arguments. Check usage with `python covertype_training.py --help`.

### Run the same code with different epoch counts

```bash
python covertype_training.py --epochs 30
python covertype_training.py --epochs 50
python covertype_training.py --epochs 100
```

To execute several durations sequentially in a shell:

```bash
for epochs in 30 50 100; do
    python covertype_training.py --epochs "$epochs" || break
done
```

Each invocation starts **fresh training** for all 45 configurations and creates a separate timestamped directory. It does not resume or extend the previous run. For image/tabular training, cosine scheduling uses `T_max=epochs`, so a 30-epoch run is not the first 30 epochs of a 100-epoch run. To compare prefixes of one identical trajectory, run 100 epochs once and inspect its epoch CSV.

For language, choose **either** complete corpus passes or optimizer updates:

```bash
python gpt2_comparison.py --epochs 2
python gpt2_comparison.py --steps 2000
```

Do not supply both options. One language epoch means a complete pass over the tokenized training corpus; one update includes gradient accumulation. For linear regression, `--epochs` is the maximum number of full-gradient updates. A short epoch budget still runs the full fixed experiment grid and is not a tiny-model smoke test.

### Results

Results go to `outputs/<experiment>_<timestamp>/`, and datasets to `dataset_cache/`. Each run records its settings, source hashes, metrics and (for neural networks) final checkpoints. Seed summaries and plots are generated after the configurations finish. Classification summaries for epochs 1–30 or 1–50 are produced only if the requested window is complete. Changing epochs does not overwrite previous results.

```bash
mkdir -p outputs
python -m pip freeze > outputs/environment.txt
```

### Adding another experiment script

Place the new entry point beside these scripts. Reuse `engine.common.budget` for a duration-only CLI and `engine.common.output` for a new output directory; define dataset, model, optimizer settings and seeds explicitly in code. A new model requires its own construction and optimizer-parameter routing; renaming a script does not change its model. Add the new entry point to the table, document changes from the paper, and validate its metrics and parameter coverage before full runs.

`covertype_training.py` replaces the former `covertype_fttransformer.py`; its experiment behavior is unchanged by the rename. Suggested alternative architectures have not been added.

See [CURRENT_VS_PDF.md](CURRENT_VS_PDF.md) for the current protocol comparison and [INCONSISTENCIES.md](INCONSISTENCIES.md) for the detailed original-code audit. This package is not a claim that the paper's numerical results have been reproduced.

## Fixed protocols

Classification uses batch size 128, cosine LR decay to zero over the requested epochs, AdamW betas `(0,0)`, SGD/Muon momentum zero, epsilon `1e-8`. AdamW and SGD weight decay is `0.001`. Muon matrix weights have no weight decay in the supplied implementation. Auxiliary AdamW LR is **fixed at 0.001**, with weight decay `0.01` on CIFAR and `0.001` on Covertype (Tables 9/13).

| Optimizer | CIFAR fixed LR grid (new extension) | Covertype fixed LR grid (Table 15) |
|---|---|---|
| AdamW | 0.0001, 0.0003, 0.001, 0.003, 0.01 | 0.0001, 0.0003, 0.001, 0.003, 0.01 |
| SGD | 0.01, 0.02, 0.05, 0.1, 0.2 | 0.01, 0.02, 0.05, 0.1, 0.2 |
| Muon | 0.002, 0.005, 0.01, 0.02, 0.05 | 0.001, 0.002, 0.005, 0.01, 0.02 |

The PDF supplies only one LR per optimizer for CIFAR. Its five-point grids are therefore explicitly new, fixed experimental choices, containing the Table 9 rates; they are not attributed to the paper.

- **CIFAR:** original car/plane labels merged into one of nine targets. Retain 5% of cars, 95% of planes and all other classes in training. Test retains 50% of cars and planes. S0 is the original car class. The original torchvision ResNet with BasicBlock `[1,1,1,1]`, 7×7 stride-2 stem and maxpool is retained. No augmentation is added. Initialization uses the supplied `initialize_weights`, with the classifier count corrected to nine.
- **Covertype:** binary target `Cover_Type == 2`; S0 is explicitly Aspen (`Cover_Type == 5`). 80/20 stratified split. Numerical features standardized using training data only; wilderness/soil one-hots converted to two categorical columns. Original rtdl model: token width 32, three blocks, hidden FFN width 64, attention dropout 0.2, FFN dropout 0.1 and a 32-to-2 head.
- **Language:** original SimpleGPT (12 layers, 12 heads, width 768, tied embeddings), byte-level BPE vocabulary 32,000, WikiText-103 fast-ai archive, sequence length 1024. Paper Table 17 settings: AdamW `(0.9,0.999)`, LR 0.0005, decay 0.01; SGD momentum 0.9; Muon momentum 0.95 and LR 0.02, with source-defined auxiliary AdamW. Microbatch 32 × 16 accumulation = effective batch 512. No scheduler or gradient clipping is introduced. Muon's hardware-dependent orthogonalization precision and aspect-ratio scaling are retained. Both language experiments start from scratch.
- **Linear:** original standardized inputs/targets divided by sqrt(n), PCA fractions 10/30/50/70/100%, k = 3/5/10/20 selected by original standardized row norms, D = 0.1/0.3/1 and shared η = 1/(c λmax), c = 100/300/1000. Full deterministic PCA and float64 replace unseeded automatic PCA/float32. Right-censored trajectories are explicitly marked and excluded from entry fits.

## Outputs and meanings

All output folders are timestamped under `outputs/`; caches live under `dataset_cache/`. Nothing is automatically selected using test accuracy.

Classification saves epoch zero and every epoch; training and test CE, conditional group CE, group counts and group accuracy. Here `L0 = sum(minority CE)/N`, `L1 = sum(majority CE)/N`, so `loss = L0 + L1`. `group0_mean_loss` and `group1_mean_loss` use each group's own count. Accuracy is percent. Train evaluation disables dropout and uses fixed BatchNorm buffers.

Seed means and **sample standard deviations** are computed at each epoch separately for every optimizer/LR. The number of contributing seeds is retained. Window tables average epochs 1–30 and 1–50, excluding epoch zero and omitting incomplete windows. Threshold CSVs report the closest cumulative majority-accuracy value, as in table captions, plus the first-crossing epoch separately. These are cumulative **epoch evaluation** averages, not online minibatch accuracies. For CIFAR Tables 3/10/11, use the base-rate rows; the unspecified “three other seeds” from Table 11 cannot be recovered.

Geometry preserves the supplied detailed implementation: raw pre-update minibatch support/rank, full-train eval-mode gradients at epoch boundaries, numerical-rank tolerance sensitivity, per-layer CSVs, sample-prefix and main-LR-weighted prefix means. `table12_full_gradient.csv` samples epoch boundaries every five epochs. These diagnostics are **not the theoretical pre-entry Mθ**, since entry time is unknown. The block rank excludes auxiliary AdamW parameters. Epoch curves and prefix curves describe different quantities.

Linear output includes status, actual update count and continuous clock ηk, legacy one-based notebook index, L/L0 with their target constants, both gradient norms, paired relative differences and scaling fits. The initial point is k=0; stationary points are excluded from the open entry zone. A sufficient minority-bound check `||X0ᵀ y0|| ≤ ψD` is recorded rather than assumed.

Language losses are token-weighted **training windows**, conditional on the rarest 5% versus other 95% of observed non-special token types, not 5% of token mass. No held-out validation is claimed. Figure 7's pretrained reference checkpoint and baseline values are absent; plots deliberately show raw losses. Short final microbatches are token-weighted for gradients, and a short final accumulation group is applied for an epoch budget.


## Covertype geometry experiment

Run `python covertype_geometry.py --epochs 50`. This uses the same Covertype preprocessing, FT-Transformer architecture and initialization as the existing classification experiment. It uses three paired seeds (40,41,42), matching the geometry protocol on CIFAR; the Covertype LR sweep now also uses these three seeds.

Fixed rates: AdamW 0.001, SGD 0.05, Muon 0.005, auxiliary AdamW 0.001. Batch size 128, zero momentum/betas, decay 0.001 on AdamW/SGD/auxiliary parameters, no decay on Muon matrices, and cosine scheduling. Only epochs are exposed on the command line.

Outputs under `outputs/covertype_geometry_<timestamp>/`:

- `fttransformer_epoch_curves.png`: minority/majority train accuracy and full-gradient sqrt(support)/sqrt(sum of block ranks), mean ± sample SD across seeds.
- `fttransformer_running_factors.png`: update-weighted and main-LR-weighted running means of sqrt(support) and sqrt(sum of block ranks), sampled at epoch ends.
- `epoch_summary.csv`, `geometry_every_5_epochs.csv`, `prefix_factors_per_seed.csv`, `prefix_factor_summary.csv`.
- Per optimizer/seed: `steps.csv`, `epochs.csv`, `matrix_layers.csv`, optimizer settings, initialization hash and final checkpoint.

Raw gradients exclude weight decay and optimizer transforms. Numerical matrix ranks are measured only on Muon's internal Linear weights; embeddings, raw tokenizer/CLS parameters, normalization and classification heads remain in auxiliary AdamW. Their parameters still contribute to the global support diagnostic. The rank threshold follows the CIFAR implementation: max(matrix shape) × dtype epsilon × largest singular value, with tolerance-sensitivity and effective-rank diagnostics also saved.

These are empirical geometric factors along training. Exact pre-entry M_theta cannot be measured without knowing the entry time. The support curves on SGD are diagnostics of its gradient, not the theoretical GD factor (which is 1). SVD is performed at every update and a full training gradient is computed at every epoch boundary, so this run costs more than the accuracy-only experiment.

Seed update (2026-11-30): all multi-seed training/geometry experiments use 40, 41, 42. GPT-2 comparison retains only seed 43. Linear regression remains deterministic (full PCA and zero initialization), without a random-seed sweep.
