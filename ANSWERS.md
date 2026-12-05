---
noteId: "9adab130ee9411f1b2c3177517b8c7f2"
tags: []

---

# Nov 4 assignment: questions and CIFAR-10 replication

Paper: Wang, Belkin, and Wang, "General and Efficient Steering of Diffusion Models" (ICML 2026), [arXiv:2602.11395](https://arxiv.org/abs/2602.11395). Code: `na-rfm` at `8e9619bc`, Training-Free-Guidance at `f8d17f3`.

The replication commands and the two library fixes are in `README.md`. Numbers below are from `results/summary.json`, produced by `python -u replicate_cifar10.py all` on an Apple M2 Max. Sampling used MPS. The RFM fits used the CPU, because the trainer's low-rank SVD does not run on MPS. Seeds are 0–255, DDIM uses 100 steps, and each reported row uses 256 images per class.

## 3a. Why both FID and accuracy? What does FID measure?

Accuracy and FID answer different questions, and a method can win one while losing the other.

**Accuracy** is the fraction of generated images that an independent classifier calls the target class. This replication uses the paper's evaluator, ConvNeXt-Tiny fine-tuned on CIFAR-10 (`ahsanjavid/convnext-tiny-finetuned-cifar10`), averaged over the ten classes. It measures whether the steering moved the sample onto that class. It does not measure whether the image still looks like a real CIFAR-10 image. A blurry, oversaturated, or collapsed image can score as the right class.

**FID** (Fréchet Inception Distance) compares two sets of images in the feature space of an Inception network. Each set is summarized as a Gaussian: a mean feature vector and a covariance. FID is the Fréchet distance between those two Gaussians. Lower is better. Here the reference set for a class is that class's 6,000 real CIFAR-10 images (5,000 train + 1,000 test), and the generated set is the 256 samples of that class. The ten class FIDs are then averaged. So FID, in this experiment, measures how close the generated class distribution is to the real class distribution. It penalizes both poor image quality and missing diversity. It does not, by itself, say whether the images are the class you asked for: an unguided sample of a sharp airplane has a fine airplane FID and the wrong class if you asked for a car.

The paper's own rows show the split. At 2,048 images per class (Table 2), noise alignment with \(\lambda = 8\) reaches about 80% accuracy but FID 120, while \(\lambda = 3\) is only about 62% accurate with FID 99. Pushing the early denoising step harder hits the class more often and pulls the samples off the real-image distribution. NA-RFM is the combination that keeps both: 96.6% accuracy and FID 41.4, close to RFM-only on FID (40.3) and higher on accuracy (94.8%). Accuracy alone would rank \(\lambda = 8\) as a success. FID alone would not show that unguided images, however natural, are not the requested class.

FID also has a sample-size bias: with fewer generated images the estimate is worse, and the score goes up. Table 2 used 2,048 images per class. This replication uses 256, so its FIDs sit above Table 2 even when the sampler is the same. Compare FID across rows only at the same image count. Accuracy does not have that bias. At 256 images per class the paper reports 97.9% for NA-RFM on encoder block 9 (Figure 7) and 94.3% for RFM applied on every step (Figure 8).

## 3b. Steering toward a new class

The diffusion model stays frozen. It is unconditional, and the new class does not have to be a label it was trained with. What you build offline is a pair of guidance signals, then you sample with the same two-stage schedule as CIFAR-10.

**Experimental setup**

1. Pick the pretrained unconditional model and a fixed sampler (here, 100-step DDIM).
2. Choose where RFM reads the network. On CIFAR-10 that is U-Net input block 9, whose features are 256 channels on an \(8 \times 8\) grid, and a low noise level \(\sigma \approx 0.21\) (the model's step \(t = 60\)).
3. Fit the two Gaussian denoisers used by noise alignment: one on images of the new class (mean image plus the top PCA directions and their variances), and one on a background set that covers the distribution the model already generates. Noise alignment is the classifier-free recipe with these two denoisers, applied only while the noise level is still high (\(\sigma \ge 3.33\), \(\lambda\) around 3).
4. Fit one RFM direction. Add that same small noise to images of the new class and to background images, record block-9 features, and train the paper's binary RFM (Laplace kernel, bandwidth 100, regularization \(10^{-3}\), 5 iterations). The direction is the sign-corrected combination of the top eigenvectors. At sample time the features of that block are shifted along this direction, and the classifier-free recipe is applied again, on the later, cleaner steps.
5. Evaluate with a classifier that was not used to build the direction, and with FID (or KID) against real images of the new class. Accuracy without a quality metric will reward over-steering.

**Training data**

You need labeled images, not a retraining set for the diffusion model.

- Positives: images of the new class, enough to estimate a mean and a PCA subspace (the CIFAR denoisers use all 5,000 training images of the class) and enough held-in features for RFM (the CIFAR directions use the first 1,000 images of each class).
- Negatives / background: images from the distribution you want to steer away from. On CIFAR that is the other nine classes, and the second denoiser is fit on all 50,000 training images. For a class the model never saw, the background is a sample of the model's own training distribution, and the positives are an external set of the new concept. The paper's bird-species experiment is this case: the diffusion model is an ImageNet model, and the class images come from a species dataset.
- You do not need paired noise, class embeddings, or a differentiable classifier at sample time. The external classifier is only for the accuracy number.

## Replication

### Offline pieces

Each Gaussian denoiser is the mean image and the top 1,000 PCA directions of 5,000 training images of that class. The background denoiser uses all 50,000 training images. The figure `results/figures/pca_automobile_cat.png` shows the mean and the first eight directions for automobile and cat. Automobile directions pick up the body, wheels, and the road line; cat directions pick up a centered face and ears. That is the subspace noise alignment can denoise toward while \(\sigma\) is large.

Each RFM direction is fit on block-9 features of the first 1,000 training images per class, noised at \(\sigma \approx 0.21\) with `torch.manual_seed(0)`, with a 20% held-out split. AUC is the probability that the fit scores a held-out image of the class above a held-out image of another class.

<!-- AUC_TABLE -->

### Five settings at 256 images per class

<!-- COMPARISON_TABLE -->

The grids `results/figures/grid_*.png` are the first 16 samples of every class (seeds 0–15), one figure per setting.

<!-- PARAGRAPH -->
