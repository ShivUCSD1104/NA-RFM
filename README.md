# DSC 180 · D32 · NA-RFM replication on CIFAR-10

One notebook, `narfm_cifar10_starter.ipynb`. It installs our paper's code (na-rfm, with the TFG code it builds on),
downloads the CIFAR-10 diffusion model and CIFAR-10, and runs every step of the method once, for cars:
1. noise alignment's two Gaussian denoisers
2. the RFM direction
3. the paper's smoke test
4. 64 cars, unguided and with NA-RFM, with accuracy, FID and time

Its last section lists the replication, which is the assignment.


## Standalone report

Overleaf: upload the source ZIP as a new project, choose XeLaTeX, and select
report.tex as the main document. The ZIP contains the complete Report directory
with its contents at the archive root. For a local build, run latexmk -xelatex
report.tex from Report/.

The report uses results_section5 for the five main settings, the 2,048/class
comparison, and the noise-alignment sweep. Regenerate these assets without
resampling, from this repository root:

    python -m pip install matplotlib numpy
    python build_section5.py results_section5

To regenerate the local offline PCA panel and AUC table at the same time:

    python build_section5.py results_section5 --auc results/rfm_auc.json \
      --filters na-rfm/repro/assets/cifar10_filters

The five sample panels use each setting's ten grid16.png files. The main table
uses the top-level summary.json and timing.json. The 2,048/class table uses
na_rfm_2048/quality.json, and the sweep uses lambda_sweep.json. All generated
report assets go into Report/section5/.

The upstream checkouts, data, checkpoints, raw sample tensors, and older
results directory are local Git exclusions. The Git project can carry the
source, saved Section 5 metrics, compact grids, and report assets. To rebuild
the dependency checkouts for the local starter experiment, run:

    git clone https://github.com/isotrivial/na-rfm.git na-rfm
    git -C na-rfm checkout 8e9619bc6735b03d73056bfdc13dd3659b96e127
    git clone https://github.com/YWolfeee/Training-Free-Guidance.git na-rfm/baselines/tfg
    git -C na-rfm/baselines/tfg checkout f8d17f3ec2f0e7377dedf7b7bc62fad15f36cb77

The commands below describe the local starter run under results/. The
[Section 5 driver repository](https://github.com/vishudhshah/na-rfm)
documents the DSMLP runs corresponding to the saved Section 5 outputs.


## Coding assignment, due Friday, November 13

First, finish your checkpoint, due this Friday, November 6. Then run the notebook on a GPU (DSMLP or Colab) and do
the replication in its section 5:
- the offline parts for all ten classes
- five rows of the paper's Table 2 at 256 images per class
- a table next to Table 2, sample grids, and a paragraph on what matches and what does not

`Nov_4_assignment.pdf` has the rest of the assignment, for this week and next, and what to submit.

## Run

Open the notebook on a GPU and run all cells. On Colab nothing else is needed. Elsewhere it needs Python 3.10 or
later with `torch`, `torchvision`, `numpy`, `matplotlib` and `git`; the first cell installs the rest with pip.

## Local starter experiment

`replicate_cifar10.py` is the section 5 replication: Gaussian denoisers and RFM directions for all ten classes,
then the five settings at 256 images per class (seeds 0–255, 100 DDIM steps), then accuracy, FID, time, the
comparison table, and the sample grids.

Software, from the course conda env:

```bash
conda activate dsc-capstone
python -m pip install datasets scikit-learn scipy transformers gdown
```

Versions pinned by the script, matching the starter notebook:

- na-rfm `8e9619bc6735b03d73056bfdc13dd3659b96e127` (cloned into `na-rfm/`)
- Training-Free-Guidance `f8d17f3ec2f0e7377dedf7b7bc62fad15f36cb77` (cloned into `na-rfm/baselines/tfg/`)

Two code fixes, applied by `replicate_cifar10.py setup` and already present in this checkout:

- `na-rfm/repro/evaluate_saved_samples.py` loads CIFAR-10 as `uoft-cs/cifar10` instead of the retired name `cifar10`.
- `na-rfm/baselines/tfg/evaluations/utils/torch_sqrtm.py` imports `scipy.linalg._matfuncs_sqrtm` before the private
  `within_block_loop` import, which SciPy 1.16+ otherwise rejects.

The checkpoint is TFG's `openai_cifar10.pt` (md5 `2754c3e3c778ef6e0ab98e8aacaefaf9`), downloaded with

```bash
python -m gdown 1eInndCjx389Tl45kfmntVo23f_-82bHl -O na-rfm/data/checkpoints/openai_cifar10.pt
```

CIFAR-10 comes from Hugging Face (`uoft-cs/cifar10`). The script writes the training images to
`cifar10/train_by_class/label_0` … `label_9`, which is the layout `pca/build_filters.py` reads.

Device: CUDA if it is available, otherwise Apple MPS, otherwise CPU. Override with `DEVICE=cuda` or `DEVICE=mps`.
Sampling runs on that device. The RFM fit uses CUDA when it is available, and the CPU otherwise: on Apple MPS the
trainer's low-rank SVD falls back to the CPU one matrix at a time and is slower than a CPU fit. The fit is the
paper's, with bandwidth 100, regularization \(10^{-3}\), 5 iterations, and the top 3 eigenvectors.

The numbers in `ANSWERS.md` were measured on an Apple M2 Max (sampling on MPS, RFM on CPU). A CUDA rerun uses the
same seeds, steps, and hyperparameters. The noise generator is the one in the paper's scripts, so individual
images are not bitwise-identical across devices.

```bash
cd "dsc180-d32-narfm-cifar10-starter"
python -u replicate_cifar10.py all
```

Stages can be rerun on their own. Finished class files are skipped.

| Artifact | Command |
|---|---|
| Checkpoint check, CIFAR-10 folders, both library fixes | `python -u replicate_cifar10.py setup` |
| Ten Gaussian denoisers (`na-rfm/repro/assets/cifar10_filters/`) | `python -u replicate_cifar10.py offline` |
| Ten RFM directions and held-out AUCs (`cifar10_concepts/class_k.pt`, `results/auc_table.md`) | `python -u replicate_cifar10.py offline` |
| Mean and first PCA directions of automobile and cat (`results/figures/pca_automobile_cat.png`) | `python -u replicate_cifar10.py report` |
| 256 images per class for one setting, with ConvNeXt accuracy | `python -u replicate_cifar10.py sample` |
| FID against each class's 6,000 CIFAR-10 images | `python -u replicate_cifar10.py evaluate` |
| Seconds per image at batch size 64 (`results/timing.json`) | `python -u replicate_cifar10.py time` |
| Table next to Table 2 (`results/table.md`) and the five 16-image grids (`results/figures/grid_*.png`) | `python -u replicate_cifar10.py report` |

`sample` calls `repro/run_cifar10_na_rfm.py` for unguided, RFM-only, and NA-RFM, and `repro/run_cifar10_na_only.py --mode diff`
for the two noise-alignment rows. `evaluate` calls `repro/evaluate_saved_samples.py`. Noise-alignment-only writes one
file per class; the script copies those tensors into `<setting>/<class name>/samples.pt` before FID, which is the
layout the evaluator reads.
