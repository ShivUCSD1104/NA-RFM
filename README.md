# When Does Class Information Help in Diffusion Steering?

DSC 180A (D32) Q1 study of class information in held-out denoising and unconditional generation on CIFAR-10. The generation setup follows [Wang, Belkin, and Wang](https://proceedings.mlr.press/v306/wang26g.html). The experiment fits Gaussian denoisers and RFM directions for all ten CIFAR-10 classes, then compares five settings at 256 images per class: unguided, noise alignment at λ = 3 and 8, RFM-only, and full NA-RFM. The report also examines a five-point λ sweep and full NA-RFM at 2,048 images per class.

The starter notebook demonstrates the method on automobiles. The standalone LaTeX report is in [Report/](Report/), and the saved report metrics and sample grids are in [results_section5/](results_section5/).

## Setup

Run from the repository root. Use a CUDA-enabled PyTorch environment on DSMLP or Colab for the full sampling and timing runs. With the course environment:

```bash
conda activate dsc-capstone
python -m pip install torch torchvision numpy matplotlib datasets scikit-learn scipy transformers gdown

git clone https://github.com/isotrivial/na-rfm.git na-rfm
git -C na-rfm checkout 8e9619bc6735b03d73056bfdc13dd3659b96e127
git clone https://github.com/YWolfeee/Training-Free-Guidance.git na-rfm/baselines/tfg
git -C na-rfm/baselines/tfg checkout f8d17f3ec2f0e7377dedf7b7bc62fad15f36cb77

DEVICE=cuda python -u replicate_cifar10.py setup
```

The clone commands are for a fresh checkout. `setup` applies two compatibility fixes: it switches the saved-sample evaluator to the `uoft-cs/cifar10` dataset identifier and loads SciPy's `_matfuncs_sqrtm` module before TFG imports `within_block_loop`.

## Data and model downloads

| Input | Location or source | Used for |
| --- | --- | --- |
| CIFAR-10 | [Hugging Face](https://huggingface.co/datasets/uoft-cs/cifar10). `setup` exports training images to `cifar10/train_by_class/label_0` through `label_9`. | Class and pooled Gaussian fits, block-9 feature extraction, and FID references. FID uses 5,000 training and 1,000 test images per class. |
| Unconditional CIFAR-10 model | `setup` downloads TFG's `openai_cifar10.pt` into `na-rfm/data/checkpoints/` and verifies MD5 `2754c3e3c778ef6e0ab98e8aacaefaf9`. | Offline feature extraction and sampling. |
| CIFAR-10 ConvNeXt-Tiny | [Model on Hugging Face](https://huggingface.co/ahsanjavid/convnext-tiny-finetuned-cifar10), loaded by the evaluation code. | Target-class accuracy. |

## Run the experiments

The local driver uses 100 DDIM steps and seeds 0–255 per class for all five settings. Finished class files are skipped on reruns.

| Stage | Command | Output |
| --- | --- | --- |
| Fit the Gaussian denoisers and ten RFM directions | `DEVICE=cuda python -u replicate_cifar10.py offline` | PCA arrays in `na-rfm/repro/assets/cifar10_filters/`, RFM directions in `na-rfm/repro/assets/cifar10_concepts/`, and held-out AUCs in `results/rfm_auc.json` |
| Sample all five settings and score target accuracy | `DEVICE=cuda python -u replicate_cifar10.py sample` | Per-class sample files and accuracy artifacts under `results/` |
| Compute classwise FID | `DEVICE=cuda python -u replicate_cifar10.py evaluate` | Evaluation files under `results/` |
| Measure seconds per image at batch size 64 | `DEVICE=cuda python -u replicate_cifar10.py time` | `results/timing.json` |
| Run the full local pipeline | `DEVICE=cuda python -u replicate_cifar10.py all` | Local run results, tables, and figures under `results/` |

The report uses the saved Section 5 evaluation under `results_section5/`. The [Section 5 driver repository](https://github.com/vishudhshah/na-rfm) documents the DSMLP setup and `python section5_driver.py` for the five main rows, plus `python section5_extra.py` for the 2,048-image run and the λ sweep. A fresh run of this repository's local driver writes to `results/`. Device and timing differences can affect a rerun. Compare Section 5 timings at batch size 64, and read the paper's timings in seconds per 16 images on an A100.

## Held-out Gaussian denoising

[narfm_denoising_extension.ipynb](narfm_denoising_extension.ipynb) compares correct-class, pooled, and wrong-class Gaussian filters on 320 CIFAR-10 test images. It runs on CPU using the saved PCA arrays from the offline stage and the CIFAR-10 test split, without loading a diffusion checkpoint or generated samples.

From the repository root:

    conda activate dsc-capstone
    python -m pip install jupyterlab ipykernel
    python -m ipykernel install --user --name dsc-capstone --display-name "Python (dsc-capstone)"
    jupyter lab narfm_denoising_extension.ipynb

Select **Python (dsc-capstone)** and run all cells. The notebook downloads the test split through Hugging Face by default. For an offline run, point CIFAR10_TEST_PARQUET at a local copy of the official test Parquet file.

| Extension result | Output under Report/extension/ |
| --- | --- |
| Per-image paired MSE and chosen test indices | denoising_losses.csv |
| Mean MSE table at rank 1,000 | denoising_rows.tex |
| Relative MSE across noise levels and PCA ranks | denoising_comparison.png |

| Correction scaling and per-class comparisons | correction_and_classes.png, strength_rows.tex, class_rows.tex |
| Paired bootstrap intervals and rank results | paired_rows.tex, rank_rows.tex |

## Figures and tables

Rebuild the report assets from the saved evaluations without a GPU:

```bash
python -m pip install numpy matplotlib
python build_section5.py results_section5
```

To regenerate the offline AUC table and PCA figure as well, run the offline stage above, then:

```bash
python build_section5.py results_section5 \
  --auc results/rfm_auc.json \
  --filters na-rfm/repro/assets/cifar10_filters
```

| Report result | Input | Output under `Report/section5/` |
| --- | --- | --- |
| Five panels showing seeds 0–15 for each target class | Ten `grid16.png` files per setting in `results_section5/` | `unguided.png`, `na_only_lam3.png`, `na_only_lam8.png`, `rfm_only_every_step.png`, `na_rfm.png` |
| Main accuracy, FID, and timing table | `results_section5/summary.json`, `timing.json`, and the published Table 2 | `main_rows.tex` |
| Full NA-RFM at 256 and 2,048 images per class | Top-level `summary.json`, `na_rfm_2048/quality.json`, and the published Table 2 | `sample_count_rows.tex` |
| Noise-alignment strength sweep | `results_section5/lambda_sweep.json` | `lambda_sweep.png` |
| Automobile and cat means and the first eight PCA directions | Locally saved PCA arrays | `pca.png` |
| Ten held-out RFM AUCs | `results/rfm_auc.json` from the local offline fits | `auc_rows.tex` |

The numerical appendix also tabulates the per-class accuracy and FID and the strength sweep from the saved Section 5 JSON files. Run python build_generation_appendix.py results_section5 to regenerate those three tables.

Compile the report from `Report/` with `latexmk -xelatex report.tex`. To replace the sources in an existing Overleaf project, upload the contents of `Report/` and keep the checkpoint project's compiler settings. The dataset, model weights, raw sample tensors, and upstream code checkouts are local Git exclusions. The saved metrics, compact sample grids, and LaTeX sources are included.
