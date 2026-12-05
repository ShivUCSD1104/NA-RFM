#!/usr/bin/env python3
"""Reproduce the CIFAR-10 NA-RFM experiment from the Nov 4 assignment.

The sampling, accuracy, and FID measurements call the paper's scripts
(na-rfm at 8e9619b, Training-Free-Guidance at f8d17f3). This file builds the
ten class assets those scripts expect, then runs the five settings in
section 5 of the starter notebook: 256 images per class, seeds 0–255,
100 DDIM steps.

Stages, each resumable:
  setup     library fixes, checkpoint, CIFAR-10 exported by class
  offline   Gaussian denoisers, block-9 features, ten RFM directions
  sample    the five generation settings
  evaluate  FID against each class's 6,000 CIFAR-10 images
  time      seconds per image at batch size 64
  report    PCA figure, sample grids, and the comparison table
  all       every stage above
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

STARTER = Path(__file__).resolve().parent
REPO = STARTER / "na-rfm"
TFG = REPO / "baselines" / "tfg"
CKPT = REPO / "data" / "checkpoints" / "openai_cifar10.pt"
CKPT_MD5 = "2754c3e3c778ef6e0ab98e8aacaefaf9"
CKPT_GDOWN_ID = "1eInndCjx389Tl45kfmntVo23f_-82bHl"
BY_CLASS = STARTER / "cifar10" / "train_by_class"
FILTERS = REPO / "repro" / "assets" / "cifar10_filters"
CONCEPTS = REPO / "repro" / "assets" / "cifar10_concepts"
ACTIVATIONS = REPO / "repro" / "assets" / "cifar10_block9_t60.pt"
RESULTS = STARTER / "results"
FIGURES = RESULTS / "figures"

NARFM_COMMIT = "8e9619bc6735b03d73056bfdc13dd3659b96e127"
TFG_COMMIT = "f8d17f3ec2f0e7377dedf7b7bc62fad15f36cb77"
CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
PCA_CLASSES = (1, 3)  # automobile and cat
SIGMA = 0.21
RFM_TIMESTEP = 60
NUM_PER_CLASS_RFM = 1000
NUM_SAMPLES = 256
BATCH = 64
INFERENCE_STEPS = 100

# Table 2 of Wang, Belkin, and Wang (camera-ready / arXiv:2602.11395v2).
# Those FIDs and accuracies use 2,048 images per class. Times are seconds for
# a batch of 16 on an A100, not seconds per image.
PAPER_TABLE2 = {
    "na_lambda3": {"acc": 62.0, "fid": 99.0, "time_s": 5.8},
    "na_lambda8": {"acc": 80.0, "fid": 120.0, "time_s": 5.8},
    "rfm_only": {"acc": 94.8, "fid": 40.3, "time_s": 6.8},
    "na_rfm": {"acc": 96.6, "fid": 41.4, "time_s": 6.2},
}
# Accuracies the paper reports at 256 images per class.
PAPER_ACC_256 = {
    "rfm_only": 94.3,  # Figure 8, RFM on every step
    "na_rfm": 97.9,  # Figure 7, encoder block 9
}


def log(msg: str) -> None:
    print(msg, flush=True)


def device_name() -> str:
    forced = os.environ.get("DEVICE")
    if forced:
        return forced
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def hardware_name(device: str) -> str:
    if device == "cuda" and torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    chip = platform.processor()
    if device == "mps":
        try:
            chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except Exception:
            pass
        return f"Apple MPS ({chip})"
    return f"CPU ({chip})"


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def run(args: list[str], cwd: Path = REPO) -> None:
    log("$ " + " ".join(args))
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO}{os.pathsep}{TFG}"
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    proc = subprocess.run(args, cwd=cwd, env=env)
    if proc.returncode != 0:
        raise SystemExit(f"command failed with exit code {proc.returncode}")


def prepare_imports() -> None:
    os.chdir(REPO)
    for path in (str(REPO), str(TFG)):
        if path not in sys.path:
            sys.path.insert(0, path)


def apply_fixes() -> None:
    """The two library fixes from the starter notebook."""
    eval_path = REPO / "repro" / "evaluate_saved_samples.py"
    text = eval_path.read_text()
    old, new = 'load_dataset("cifar10")', 'load_dataset("uoft-cs/cifar10")'
    if old in text:
        eval_path.write_text(text.replace(old, new))
        log("fixed FID script: cifar10 -> uoft-cs/cifar10")
    elif new not in text:
        raise SystemExit(f"could not find the CIFAR-10 dataset load in {eval_path}")

    sqrtm = TFG / "evaluations" / "utils" / "torch_sqrtm.py"
    text = sqrtm.read_text()
    needle = "from scipy.linalg._matfuncs_sqrtm_triu import within_block_loop"
    prefix = "import scipy.linalg._matfuncs_sqrtm\n"
    if needle in text and prefix not in text:
        sqrtm.write_text(text.replace(needle, prefix + needle, 1))
        log("fixed TFG sqrtm import for SciPy 1.16+")
    elif needle not in text:
        raise SystemExit(f"could not find the sqrtm import in {sqrtm}")


def rfm_device(sample_device: str) -> str:
    """Device for the RFM fit.

    CUDA is used when sampling will use CUDA. Apple MPS is not: the trainer's
    low-rank SVD falls back to CPU one small matrix at a time and is much
    slower than running the whole fit on the CPU BLAS. The fit itself is
    unchanged.
    """
    if sample_device == "cuda":
        return "cuda"
    return "cpu"


def ensure_checkpoint() -> None:
    if CKPT.exists():
        digest = hashlib.md5(CKPT.read_bytes()).hexdigest()
        if digest != CKPT_MD5:
            raise SystemExit(f"checkpoint md5 is {digest}, expected {CKPT_MD5}")
        log(f"checkpoint OK ({CKPT.stat().st_size / 1e6:.0f} MB)")
        return
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    run([sys.executable, "-m", "gdown", CKPT_GDOWN_ID, "-O", str(CKPT)])
    digest = hashlib.md5(CKPT.read_bytes()).hexdigest()
    if digest != CKPT_MD5:
        raise SystemExit(f"downloaded checkpoint md5 is {digest}, expected {CKPT_MD5}")
    log("checkpoint downloaded")


def export_cifar() -> None:
    if (BY_CLASS / "label_9").exists() and len(list((BY_CLASS / "label_9").glob("*.png"))) == 5000:
        counts = {CLASSES[k]: len(list((BY_CLASS / f"label_{k}").glob("*.png"))) for k in range(10)}
        log(f"CIFAR-10 class folders already exported: {counts}")
        return
    from datasets import load_dataset
    from PIL import Image

    log("downloading CIFAR-10 train split and writing one folder per class")
    cifar = load_dataset("uoft-cs/cifar10", split="train")
    if list(cifar.features["label"].names) != CLASSES:
        raise SystemExit(f"unexpected CIFAR-10 label names: {cifar.features['label'].names}")
    labels = np.array(cifar["label"])
    for i, img in enumerate(cifar["img"]):
        folder = BY_CLASS / f"label_{int(labels[i])}"
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.asarray(img)).save(folder / f"{i:05d}.png")
        if i % 10000 == 0:
            log(f"  wrote {i} / {len(labels)}")
    counts = {CLASSES[k]: len(list((BY_CLASS / f"label_{k}").glob("*.png"))) for k in range(10)}
    log(f"CIFAR-10 exported: {counts}")


def smoke_unet(device: str) -> None:
    prepare_imports()
    from na_rfm.model_loaders import load_openai_unet

    log(f"loading U-Net on {device} for a one-step check")
    unet = load_openai_unet(str(CKPT), image_size=32, device=device)
    x = torch.randn(2, 3, 32, 32, device=device)
    t = torch.tensor([50, 50], device=device)
    with torch.no_grad():
        out = unet(x, t)
    shape = tuple(out.shape) if torch.is_tensor(out) else "tuple"
    log(f"U-Net forward OK, output {shape}")
    del unet, out, x
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()


def setup(device: str) -> None:
    apply_fixes()
    ensure_checkpoint()
    export_cifar()
    smoke_unet(device)
    log_schedule()


def log_schedule() -> None:
    prepare_imports()
    from na_rfm.ddim_sampling import build_ddim_schedule

    schedule = build_ddim_schedule(1000, INFERENCE_STEPS, 0.0001, 0.02, "cpu")
    sigmas = schedule.sigmas.detach().cpu().numpy()
    payload = {
        "n_steps": int(sigmas.shape[0]),
        "sigma_step0": float(sigmas[0]),
        "sigma_step50": float(sigmas[50]),
        "sigma_step51": float(sigmas[51]),
        "sigma_last": float(sigmas[-1]),
        "sigma_max": float(sigmas.max()),
        "note": (
            "Noise-alignment-only uses DDIM steps 0 through 50 inclusive "
            "(the paper script's --start-step 0 --end-step 50). "
            "NA-RFM uses sigma >= 3.33 for noise alignment and sigma in [0.01, 11.69] for RFM."
        ),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "ddim_sigmas.json").write_text(json.dumps(payload, indent=2) + "\n")
    log(
        "DDIM sigmas: "
        f"step0={payload['sigma_step0']:.2f}, step50={payload['sigma_step50']:.2f}, "
        f"step51={payload['sigma_step51']:.2f}, last={payload['sigma_last']:.4f}, "
        f"max={payload['sigma_max']:.2f}"
    )


def build_filters() -> None:
    missing = [str(k) for k in range(10) if not (FILTERS / f"class_{k}.pt").exists()]
    need_full = not (FILTERS / "full_dataset.pt").exists()
    if not missing and not need_full:
        log("Gaussian denoisers already built")
        return
    cmd = [
        sys.executable,
        "pca/build_filters.py",
        "--image-root",
        str(BY_CLASS),
        "--output-dir",
        str(FILTERS),
        "--image-size",
        "32",
        "--components",
        "1000",
        "--backend",
        "cpu",
    ]
    if need_full:
        run(cmd + ["--full-dataset", "--num-images", "0"])
    if missing:
        run(cmd + ["--classes", *missing, "--num-images", "5000"])
    log("Gaussian denoisers written to " + str(FILTERS))


def collect_features(device: str) -> tuple[torch.Tensor, torch.Tensor]:
    if ACTIVATIONS.exists():
        saved = torch.load(ACTIVATIONS, map_location="cpu", weights_only=False)
        log(f"loaded cached block-9 features {tuple(saved['H'].shape)}")
        return saved["H"], saved["labels"]

    from datasets import load_dataset
    from torch.utils.data import DataLoader, TensorDataset

    from na_rfm.activation_collection import collect_activations
    from na_rfm.model_loaders import load_openai_unet

    log("loading CIFAR-10 to collect block-9 features at sigma ≈ 0.21")
    cifar = load_dataset("uoft-cs/cifar10", split="train")
    labels_np = np.array(cifar["label"])
    pixels = np.stack([np.asarray(img) for img in cifar["img"]])
    first = np.concatenate([np.flatnonzero(labels_np == k)[:NUM_PER_CLASS_RFM] for k in range(10)])
    images = torch.from_numpy(pixels[first]).permute(0, 3, 1, 2).float() / 127.5 - 1
    loader = DataLoader(
        TensorDataset(images, torch.from_numpy(labels_np[first]).long()),
        batch_size=250,
    )
    unet = load_openai_unet(str(CKPT), image_size=32, device=device)
    torch.manual_seed(0)
    log(f"collecting activations on {device} (10,000 images, one forward each)")
    t0 = time.time()
    H, H_labels = collect_activations(
        unet,
        loader,
        block_name="input_blocks_9",
        alpha_prod_t=1 / (1 + SIGMA**2),
        timestep=RFM_TIMESTEP,
        device=device,
    )
    log(f"features h: {tuple(H.shape)} in {time.time() - t0:.0f} s")
    ACTIVATIONS.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"H": H, "labels": H_labels, "sigma": SIGMA, "timestep": RFM_TIMESTEP, "seed": 0}, ACTIVATIONS)
    del unet
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()
    return H, H_labels


def fit_rfm(device: str) -> dict:
    prepare_imports()
    from na_rfm.rfm_training import RFMTrainConfig, get_direction, train_binary_rfm

    train_device = rfm_device(device)

    CONCEPTS.mkdir(parents=True, exist_ok=True)
    H, H_labels = collect_features(device)
    aucs = {}
    for k, name in enumerate(CLASSES):
        out = CONCEPTS / f"class_{k}.pt"
        if out.exists():
            saved = torch.load(out, map_location="cpu", weights_only=False)
            aucs[name] = float(saved["auc"])
            log(f"{name}: AUC {aucs[name]:.3f} (cached)")
            continue
        log(f"fitting RFM direction for {name} (class {k}) on {train_device}")
        t0 = time.time()
        config = RFMTrainConfig(
            bandwidth=100.0, reg=1e-3, n_iters=5, top_k=3, device=train_device, verbose=True
        )
        result = train_binary_rfm(H, H_labels, target_value=k, config=config)
        direction = get_direction(result, topk=3).cpu()
        torch.save(
            {
                "direction": direction,
                "eigenvectors": result.eigenvectors.cpu(),
                "eigenvalues": result.eigenvalues.cpu(),
                "sign": int(result.sign),
                "auc": float(result.best_auc),
                "block_name": "input_blocks_9",
                "timestep": RFM_TIMESTEP,
                "sigma": SIGMA,
            },
            out,
        )
        aucs[name] = float(result.best_auc)
        log(f"{name} against the rest: AUC {aucs[name]:.3f} ({time.time() - t0:.0f} s)")
        del result, direction
        if device == "mps":
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()
    (RESULTS / "rfm_auc.json").write_text(json.dumps(aucs, indent=2) + "\n")
    return aucs


def offline(device: str) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    prepare_imports()
    build_filters()
    fit_rfm(device)


def settings() -> list[dict]:
    wide = ["--rfm-sigma-lo", "0", "--rfm-sigma-hi", "1000"]
    return [
        {
            "key": "unguided",
            "title": "Unguided",
            "kind": "na_rfm",
            "extra": ["--gaussian-strength", "0", "--rfm-strength", "0"],
        },
        {
            "key": "na_lambda3",
            "title": "Noise alignment only, λ = 3",
            "kind": "na_only",
            "strength": 3.0,
            "extra": ["--mode", "diff", "--strength", "3", "--start-step", "0", "--end-step", "50", "--eval-mode", "hf_convnext"],
        },
        {
            "key": "na_lambda8",
            "title": "Noise alignment only, λ = 8",
            "kind": "na_only",
            "strength": 8.0,
            "extra": ["--mode", "diff", "--strength", "8", "--start-step", "0", "--end-step", "50", "--eval-mode", "hf_convnext"],
        },
        {
            "key": "rfm_only",
            "title": "RFM only (all steps)",
            "kind": "na_rfm",
            "extra": ["--gaussian-strength", "0", "--rfm-strength", "1", "--cfg-scale", "2", *wide],
        },
        {
            "key": "na_rfm",
            "title": "NA-RFM",
            "kind": "na_rfm",
            "extra": [],
        },
    ]


def sample_count(path: Path) -> int:
    if not path.exists():
        return 0
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        obj = obj.get("samples", obj.get("images"))
    if not torch.is_tensor(obj):
        return 0
    return int(obj.shape[0])


def na_only_raw_path(raw_dir: Path, class_name: str, strength: float) -> Path:
    return raw_dir / (
        f"{class_name}_mode=diff_str={float(strength)}_seeds={NUM_SAMPLES}_start=0_end=50.pt"
    )


def stage_na_only(raw_dir: Path, staged_dir: Path, strength: float) -> None:
    """Copy the NA-only script's one-file-per-class output into class folders."""
    for k, name in enumerate(CLASSES):
        src = na_only_raw_path(raw_dir, name, strength)
        if not src.exists():
            continue
        dest_dir = staged_dir / name
        dest = dest_dir / "samples.pt"
        if sample_count(dest) >= NUM_SAMPLES and (dest_dir / "metrics.json").exists():
            continue
        payload = torch.load(src, map_location="cpu", weights_only=False)
        samples = payload["samples"]
        preds = payload["predictions"]
        if torch.is_tensor(preds):
            preds = preds.tolist()
        correct = sum(int(p) == k for p in preds)
        total = int(samples.shape[0])
        dest_dir.mkdir(parents=True, exist_ok=True)
        torch.save(samples, dest)
        metrics = {
            "class_idx": k,
            "class_name": name,
            "correct": correct,
            "total": total,
            "accuracy": float(payload["accuracy"]),
            "eval_mode": payload.get("eval_mode", "hf_convnext"),
            "predictions": [int(p) for p in preds],
        }
        (dest_dir / "metrics.json").write_text(json.dumps(metrics) + "\n")
        log(f"staged {name}: accuracy {metrics['accuracy']:.1f}%")


def sample(device: str) -> None:
    prepare_imports()
    for spec in settings():
        staged = RESULTS / spec["key"]
        if spec["kind"] == "na_rfm":
            missing = [
                str(k)
                for k, name in enumerate(CLASSES)
                if sample_count(staged / name / "samples.pt") < NUM_SAMPLES
                or not (staged / name / "metrics.json").exists()
            ]
            if not missing:
                log(f"{spec['key']}: all {NUM_SAMPLES} images per class already saved")
                continue
            cmd = [
                sys.executable,
                "repro/run_cifar10_na_rfm.py",
                "--classes",
                ",".join(missing),
                "--num-samples",
                str(NUM_SAMPLES),
                "--batch-size",
                str(BATCH),
                "--seed-start",
                "0",
                "--inference-steps",
                str(INFERENCE_STEPS),
                "--device",
                device,
                "--model-path",
                str(CKPT),
                "--filters-dir",
                str(FILTERS),
                "--concepts-root",
                str(CONCEPTS),
                "--output-dir",
                str(staged),
                "--eval-mode",
                "hf_convnext",
                *spec["extra"],
            ]
            log(f"sampling {spec['title']} for classes {missing}")
            run(cmd)
        else:
            raw = RESULTS / f"{spec['key']}_raw"
            strength = float(spec["strength"])
            missing_idx = [
                k
                for k, name in enumerate(CLASSES)
                if sample_count(na_only_raw_path(raw, name, strength)) < NUM_SAMPLES
            ]
            if missing_idx:
                if len(missing_idx) == 10:
                    cmd = [
                        sys.executable,
                        "repro/run_cifar10_na_only.py",
                        "--all-classes",
                        "--num-seeds",
                        str(NUM_SAMPLES),
                        "--inference-steps",
                        str(INFERENCE_STEPS),
                        "--batch-size",
                        str(BATCH),
                        "--device",
                        device,
                        "--filters-dir",
                        str(FILTERS),
                        "--output-dir",
                        str(raw),
                        *spec["extra"],
                    ]
                    log(f"sampling {spec['title']} for all classes")
                    run(cmd)
                else:
                    for k in missing_idx:
                        cmd = [
                            sys.executable,
                            "repro/run_cifar10_na_only.py",
                            "--class-idx",
                            str(k),
                            "--num-seeds",
                            str(NUM_SAMPLES),
                            "--inference-steps",
                            str(INFERENCE_STEPS),
                            "--batch-size",
                            str(BATCH),
                            "--device",
                            device,
                            "--filters-dir",
                            str(FILTERS),
                            "--output-dir",
                            str(raw),
                            *spec["extra"],
                        ]
                        log(f"sampling {spec['title']} for {CLASSES[k]}")
                        run(cmd)
            stage_na_only(raw, staged, strength)


def evaluate(device: str) -> None:
    prepare_imports()
    # TFG's FID sqrtm path needs float64, which Apple MPS does not support.
    eval_device = "cpu" if device == "mps" else device
    if eval_device != device:
        log(f"FID on {eval_device} (MPS has no float64 for the Frechet sqrtm)")
    for spec in settings():
        root = RESULTS / spec["key"]
        out = root / "quality.json"
        if out.exists():
            log(f"{spec['key']}: FID already in {out}")
            continue
        missing = [name for name in CLASSES if sample_count(root / name / "samples.pt") < NUM_SAMPLES]
        if missing:
            raise SystemExit(f"{spec['key']} is missing samples for {missing}; run the sample stage first")
        run(
            [
                sys.executable,
                "repro/evaluate_saved_samples.py",
                "--dataset",
                "cifar10",
                "--samples-root",
                str(root),
                "--targets",
                "all",
                "--output",
                str(out),
                "--device",
                eval_device,
                "--batch-size",
                str(BATCH),
            ]
        )


def _batch_seconds(draw, device: str, repeats: int = 2) -> float:
    times = []
    for _ in range(repeats + 1):
        sync(device)
        t0 = time.time()
        with torch.no_grad():
            draw()
        sync(device)
        times.append(time.time() - t0)
    return min(times[1:])


def time_settings(device: str) -> dict:
    prepare_imports()
    from na_rfm.ddim_sampling import build_ddim_schedule
    from na_rfm.model_loaders import load_openai_unet
    from repro import run_cifar10_na_only as na_only
    from repro.run_cifar10_na_rfm import parse_args, sample_class

    log(f"timing batch size {BATCH} on {device}")
    unet = load_openai_unet(str(CKPT), image_size=32, device=device)
    rows = {}
    for spec in settings():
        if spec["kind"] == "na_rfm":
            argv = [
                "--classes",
                "1",
                "--num-samples",
                str(BATCH),
                "--batch-size",
                str(BATCH),
                "--seed-start",
                "0",
                "--inference-steps",
                str(INFERENCE_STEPS),
                "--device",
                device,
                "--model-path",
                str(CKPT),
                "--filters-dir",
                str(FILTERS),
                "--concepts-root",
                str(CONCEPTS),
                "--output-dir",
                str(RESULTS / "_timing_unused"),
                *spec["extra"],
            ]
            args = parse_args(argv)
            schedule = build_ddim_schedule(1000, args.inference_steps, 0.0001, 0.02, device)

            def draw(args=args, schedule=schedule):
                sample_class(unet=unet, schedule=schedule, class_idx=1, args=args)

        else:
            schedule = na_only.build_ddim_schedule(1000, INFERENCE_STEPS, 0.0001, 0.02, device)
            guidance = na_only.WienerGuidance(
                str(FILTERS / "class_1.pt"),
                str(FILTERS / "full_dataset.pt"),
                mode="diff",
                strength=float(spec["strength"]),
                start_step=0,
                end_step=50,
                num_components=1000,
                device=device,
            )

            def draw(schedule=schedule, guidance=guidance):
                na_only.sample_with_wiener_guidance(
                    unet,
                    schedule,
                    guidance,
                    BATCH,
                    na_only.StackedRandomGenerator(device, list(range(BATCH))),
                )

        seconds = _batch_seconds(draw, device)
        rows[spec["key"]] = {
            "seconds_per_batch": seconds,
            "batch_size": BATCH,
            "seconds_per_image": seconds / BATCH,
            "class_timed": "automobile",
            "device": device,
        }
        log(f"{spec['key']}: {seconds / BATCH:.3f} s/image ({seconds:.1f} s for {BATCH} images)")
    del unet
    (RESULTS / "timing.json").write_text(json.dumps(rows, indent=2) + "\n")
    return rows


def _as_image(v: np.ndarray) -> np.ndarray:
    return np.clip(v.reshape(3, 32, 32).transpose(1, 2, 0) / 2 + 0.5, 0, 1)


def _as_direction(u: np.ndarray) -> np.ndarray:
    u = u.reshape(3, 32, 32).transpose(1, 2, 0)
    return np.clip(0.5 + 0.5 * u / np.abs(u).max(), 0, 1)


def _load_tensor(path: Path) -> torch.Tensor:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        obj = obj.get("samples", obj.get("images"))
    return obj


def _class_accuracy(spec_key: str) -> dict | None:
    accs = []
    per = []
    for k, name in enumerate(CLASSES):
        path = RESULTS / spec_key / name / "metrics.json"
        if not path.exists():
            return None
        row = json.loads(path.read_text())
        per.append({"class": name, "accuracy": float(row["accuracy"]), "correct": row.get("correct"), "total": row.get("total")})
        accs.append(float(row["accuracy"]))
    return {"average_accuracy": float(np.mean(accs)), "classes": per}


def report() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    if all((FILTERS / f"class_{k}.pt").exists() for k in PCA_CLASSES):
        fig, axes = plt.subplots(2, 9, figsize=(13, 3.4))
        for row, k in enumerate(PCA_CLASSES):
            filt = torch.load(FILTERS / f"class_{k}.pt", map_location="cpu", weights_only=False)
            axes[row, 0].imshow(_as_image(filt["mean_patch"].numpy()))
            axes[row, 0].set_title(f"mean, {CLASSES[k]}", fontsize=9)
            for j in range(8):
                axes[row, j + 1].imshow(_as_direction(filt["eigenvectors"][:, j].numpy()))
                axes[row, j + 1].set_title(f"direction {j + 1}", fontsize=9)
        for ax in axes.flat:
            ax.axis("off")
        fig.suptitle("Gaussian denoiser: mean image and first eight PCA directions", fontsize=11)
        fig.tight_layout()
        fig.savefig(FIGURES / "pca_automobile_cat.png", dpi=160)
        plt.close(fig)
        log("wrote figures/pca_automobile_cat.png")

    timing = {}
    if (RESULTS / "timing.json").exists():
        timing = json.loads((RESULTS / "timing.json").read_text())
    aucs = {}
    if (RESULTS / "rfm_auc.json").exists():
        aucs = json.loads((RESULTS / "rfm_auc.json").read_text())
    elif all((CONCEPTS / f"class_{k}.pt").exists() for k in range(10)):
        for k, name in enumerate(CLASSES):
            saved = torch.load(CONCEPTS / f"class_{k}.pt", map_location="cpu", weights_only=False)
            aucs[name] = float(saved["auc"])
        (RESULTS / "rfm_auc.json").write_text(json.dumps(aucs, indent=2) + "\n")

    summary = {"device": device_name(), "hardware": hardware_name(device_name()), "num_samples_per_class": NUM_SAMPLES, "auc": aucs, "settings": {}}
    lines = [
        "| Setting | Our accuracy (256/class) | Paper accuracy at 256 | Paper Table 2 accuracy (2048/class) | Our FID (256/class) | Paper Table 2 FID (2048/class) | Our time (s/image, batch 64) | Paper time (s / 16 images, A100) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for spec in settings():
        acc = _class_accuracy(spec["key"])
        quality_path = RESULTS / spec["key"] / "quality.json"
        quality = json.loads(quality_path.read_text()) if quality_path.exists() else None
        paper = PAPER_TABLE2.get(spec["key"])
        row = {
            "title": spec["title"],
            "accuracy": None if acc is None else acc["average_accuracy"],
            "per_class_accuracy": None if acc is None else acc["classes"],
            "fid": None if quality is None else quality.get("average_fid"),
            "per_class_fid": None if quality is None else quality.get("classes"),
            "seconds_per_image": timing.get(spec["key"], {}).get("seconds_per_image"),
            "paper_accuracy_256": PAPER_ACC_256.get(spec["key"]),
            "paper_accuracy_2048": None if paper is None else paper["acc"],
            "paper_fid_2048": None if paper is None else paper["fid"],
            "paper_time_batch16_s": None if paper is None else paper["time_s"],
        }
        summary["settings"][spec["key"]] = row

        def fmt(value, digits=1):
            if value is None:
                return "—"
            return f"{value:.{digits}f}"

        lines.append(
            "| {title} | {acc} | {p256} | {pacc} | {fid} | {pfid} | {sec} | {ptime} |".format(
                title=spec["title"],
                acc=fmt(row["accuracy"]),
                p256=fmt(row["paper_accuracy_256"]),
                pacc=fmt(row["paper_accuracy_2048"]),
                fid=fmt(row["fid"], 1),
                pfid=fmt(row["paper_fid_2048"], 1),
                sec=fmt(row["seconds_per_image"], 3),
                ptime=fmt(row["paper_time_batch16_s"], 1),
            )
        )

        if acc is not None and all(sample_count(RESULTS / spec["key"] / name / "samples.pt") >= 16 for name in CLASSES):
            fig, axes = plt.subplots(10, 16, figsize=(16, 10.4))
            for r, name in enumerate(CLASSES):
                samples = _load_tensor(RESULTS / spec["key"] / name / "samples.pt")[:16]
                samples = samples.clamp(-1, 1)
                samples = ((samples + 1) / 2).numpy()
                for c in range(16):
                    axes[r, c].imshow(np.transpose(samples[c], (1, 2, 0)), interpolation="nearest")
                    axes[r, c].set_xticks([])
                    axes[r, c].set_yticks([])
                    for spine in axes[r, c].spines.values():
                        spine.set_visible(False)
                axes[r, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8, labelpad=28)
            fig.suptitle(f"{spec['title']}: first 16 images of each class (seeds 0–15)", fontsize=12)
            fig.tight_layout(rect=(0.05, 0.0, 1.0, 0.96))
            fig.savefig(FIGURES / f"grid_{spec['key']}.png", dpi=140)
            plt.close(fig)
            log(f"wrote figures/grid_{spec['key']}.png")

    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (RESULTS / "table.md").write_text("\n".join(lines) + "\n")
    log("wrote results/table.md and results/summary.json")

    if aucs:
        auc_lines = ["| Class | Held-out AUC |", "|---|---:|"]
        for name in CLASSES:
            if name in aucs:
                auc_lines.append(f"| {name} | {aucs[name]:.3f} |")
        (RESULTS / "auc_table.md").write_text("\n".join(auc_lines) + "\n")
        log("wrote results/auc_table.md")


def main() -> None:
    parser = argparse.ArgumentParser(description="CIFAR-10 NA-RFM replication")
    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=["setup", "offline", "sample", "evaluate", "time", "report", "all"],
    )
    args = parser.parse_args()
    device = device_name()
    RESULTS.mkdir(parents=True, exist_ok=True)
    log(f"device={device} hardware={hardware_name(device)} stage={args.stage}")
    log(f"na-rfm {NARFM_COMMIT}")
    log(f"tfg    {TFG_COMMIT}")

    stages = ["setup", "offline", "sample", "evaluate", "time", "report"] if args.stage == "all" else [args.stage]
    for stage in stages:
        log(f"\n===== {stage} =====")
        if stage == "setup":
            setup(device)
        elif stage == "offline":
            offline(device)
        elif stage == "sample":
            sample(device)
        elif stage == "evaluate":
            evaluate(device)
        elif stage == "time":
            time_settings(device)
        elif stage == "report":
            report()
    log("\ndone")


if __name__ == "__main__":
    main()
