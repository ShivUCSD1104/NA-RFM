"""Build report assets from saved results without sampling or evaluating models."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CLASSES = "airplane automobile bird cat deer dog frog horse ship truck".split()
SETTINGS = (
    ("unguided", "Unguided", None),
    ("na_only_lam3", r"NA only, $\lambda=3$", (62.0, 99.0, 5.8)),
    ("na_only_lam8", r"NA only, $\lambda=8$", (80.0, 120.0, 5.8)),
    ("rfm_only_every_step", "RFM-only", (94.8, 40.3, 6.8)),
    ("na_rfm", "NA-RFM", (96.6, 41.4, 6.2)),
)


def read_json(path):
    return json.loads(path.read_text())


def write_rows(path, rows):
    path.write_text("".join(" & ".join(row) + r" \\" + "\n" for row in rows))


def build(results, output):
    output.mkdir(parents=True, exist_ok=True)
    summary = read_json(results / "summary.json")
    timing = read_json(results / "timing.json")
    rows = []
    for key, label, paper in SETTINGS:
        metrics = summary[key]
        reference = [f"{value:.1f}" for value in paper] if paper else ["--"] * 3
        rows.append([
            label, f"{metrics['accuracy']:.2f}", f"{metrics['fid']:.2f}",
            f"{timing[key]:.3f}", *reference,
        ])

        fig, axes = plt.subplots(2, 5, figsize=(10, 4.2), layout="constrained")
        for name, axis in zip(CLASSES, axes.flat):
            grid = plt.imread(results / key / name / "grid16.png")
            axis.imshow(grid, interpolation="nearest")
            axis.set_title(name, fontsize=11)
            axis.axis("off")
        fig.savefig(output / f"{key}.png", dpi=170)
        plt.close(fig)
    write_rows(output / "main_rows.tex", rows)

    large = read_json(results / "na_rfm_2048" / "quality.json")
    if sorted(row["name"] for row in large["classes"]) != sorted(CLASSES):
        raise ValueError("Expected ten classes in the 2,048-image evaluation.")
    if any(row["num_samples"] != 2048 for row in large["classes"]):
        raise ValueError("Expected 2,048 samples per class in the larger run.")
    write_rows(output / "sample_count_rows.tex", [
        ["Section 5", "256", f"{summary['na_rfm']['accuracy']:.2f}", f"{summary['na_rfm']['fid']:.2f}"],
        ["Section 5", "2,048", f"{large['average_accuracy']:.2f}", f"{large['average_fid']:.2f}"],
        ["Paper, Table 2", "2,048", "96.6", "41.4"],
    ])

    points = sorted(read_json(results / "lambda_sweep.json"), key=lambda point: point["lam"])
    fig, axis = plt.subplots(figsize=(6.5, 3.8), layout="constrained")
    axis.plot([point["fid"] for point in points], [point["acc"] for point in points], "o-", color="#174f83")
    for point in points:
        axis.annotate(rf"$\lambda={point['lam']}$", (point["fid"], point["acc"]),
                      xytext=(7, -4), textcoords="offset points")
    axis.margins(x=0.14, y=0.12)
    axis.set(xlabel="Mean class FID (lower is better)", ylabel="Target accuracy (%)")
    axis.grid(alpha=0.22)
    fig.savefig(output / "lambda_sweep.png", dpi=180)
    plt.close(fig)


def build_offline(auc_path, filters, output):
    auc = read_json(auc_path)
    write_rows(output / "auc_rows.tex", [
        [left, f"{auc[left]:.3f}", right, f"{auc[right]:.3f}"]
        for left, right in zip(CLASSES[:5], CLASSES[5:])
    ])
    fig, axes = plt.subplots(2, 9, figsize=(10, 2.4), layout="constrained")
    for class_index, row in zip((1, 3), axes):
        mean = np.load(filters / f"mean_class_{class_index}.npy").reshape(3, 32, 32).transpose(1, 2, 0)
        basis = np.load(filters / f"eigenvectors_class_{class_index}.npy")
        row[0].imshow(np.clip((mean + 1) / 2, 0, 1))
        row[0].set_title(CLASSES[class_index], fontsize=9)
        for index, axis in enumerate(row[1:]):
            vector = basis[:, index].reshape(3, 32, 32).transpose(1, 2, 0)
            scale = float(np.max(np.abs(vector)))
            axis.imshow(np.clip(0.5 + 0.5 * vector / scale, 0, 1))
            axis.set_title(f"PC {index + 1}", fontsize=9)
        for axis in row:
            axis.axis("off")
    fig.savefig(output / "pca.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Path to results_section5")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "Report" / "section5")
    parser.add_argument("--auc", type=Path, help="Optional path to the offline rfm_auc.json")
    parser.add_argument("--filters", type=Path, help="Optional path to the exported PCA arrays")
    args = parser.parse_args()
    if bool(args.auc) != bool(args.filters):
        parser.error("--auc and --filters must be supplied together")
    build(args.results, args.output)
    if args.auc:
        build_offline(args.auc, args.filters, args.output)
