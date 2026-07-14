#!/usr/bin/env python3
"""Plot baseline and split-network MAPPO curriculum results on shared axes.

Example:
    python scripts/plot_mappo_curriculum.py \
        --baseline results/coverage/MAPPO_curriculum_FS-tar_0713_140730 \
        --ours results/coverage/MAPPO_aaai_curriculum_FS-tar_0713_232048
"""

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise SystemExit("matplotlib is required: pip install matplotlib") from exc


METRICS = (
    ("reward", "Mean reward"),
    ("coverage", "Coverage rate"),
    ("collision", "Collision rate"),
    ("out_range", "Out-of-range rate"),
    ("done_steps", "Completion steps"),
)
PHASE_LABELS = {
    "base": "Base",
    "cbf": "CBF",
    "angle": "Angle",
    "speed": "Speed",
}
PHASE_COLORS = ("#F4F7FB", "#FFF6E8", "#F2F8EE", "#F8F1FA")
METHODS = {
    "baseline": {"label": "Baseline MAPPO", "color": "#4C78A8"},
    "ours": {"label": "Ours (MAPPO-AAAI)", "color": "#E45756"},
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare baseline and MAPPO-AAAI curriculum curves.")
    parser.add_argument("--baseline", required=True,
                        help="baseline curriculum directory or baseline_curve.csv")
    parser.add_argument("--ours", required=True,
                        help="MAPPO-AAAI curriculum directory or ours_curve.csv")
    parser.add_argument("--output-dir", default="figures/mappo_curriculum_compare",
                        help="directory for generated PNG/PDF files")
    parser.add_argument("--smooth", type=int, default=3,
                        help="trailing moving-average window inside each phase; 1 disables smoothing")
    parser.add_argument("--dpi", type=int, default=300, help="PNG resolution")
    parser.add_argument("--separate", action="store_true",
                        help="also save one PNG and PDF per metric")
    return parser.parse_args()


def locate_curve(path, method):
    path = Path(path).expanduser()
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError("Result path does not exist: {}".format(path))

    preferred = path / "{}_curve.csv".format(method)
    if preferred.is_file():
        return preferred

    candidates = sorted(path.glob("*_curve.csv"))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError("No *_curve.csv found under {}".format(path))
    raise RuntimeError(
        "Multiple curve CSV files found under {}: {}".format(
            path, ", ".join(str(item.name) for item in candidates)))


def load_curve(path, method):
    curve_path = locate_curve(path, method)
    required = {
        "phase", "global_step", "local_step", "reward", "coverage",
        "collision", "out_range", "done_steps",
    }
    records = []
    with curve_path.open(newline="", encoding="utf-8-sig") as file_obj:
        reader = csv.DictReader(file_obj)
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(
                "{} is missing columns: {}".format(
                    curve_path, ", ".join(sorted(missing))))
        for row in reader:
            record = {
                "phase": row["phase"].strip().lower(),
                "global_step": int(float(row["global_step"])),
                "local_step": int(float(row["local_step"])),
            }
            for metric, _ in METRICS:
                record[metric] = float(row[metric])
            records.append(record)

    if not records:
        raise ValueError("Curve CSV is empty: {}".format(curve_path))
    records.sort(key=lambda item: item["global_step"])
    return records, curve_path


def phase_groups(records):
    groups = defaultdict(list)
    for record in records:
        groups[record["phase"]].append(record)
    return groups


def smooth_by_phase(records, metric, window):
    """Smooth each phase independently so discontinuities stay visible."""
    window = max(1, int(window))
    values = np.empty(len(records), dtype=np.float64)
    indexes_by_phase = defaultdict(list)
    for index, record in enumerate(records):
        indexes_by_phase[record["phase"]].append(index)

    for indexes in indexes_by_phase.values():
        phase_values = np.asarray([records[index][metric] for index in indexes], dtype=np.float64)
        for offset, index in enumerate(indexes):
            start = max(0, offset - window + 1)
            values[index] = np.mean(phase_values[start:offset + 1])
    return values


def phase_ranges(*record_sets):
    starts = {}
    end = 0
    for records in record_sets:
        for record in records:
            phase = record["phase"]
            phase_start = record["global_step"] - record["local_step"]
            starts[phase] = min(starts.get(phase, phase_start), phase_start)
            end = max(end, record["global_step"])

    ordered = sorted(starts.items(), key=lambda item: item[1])
    ranges = []
    for index, (phase, start) in enumerate(ordered):
        stop = ordered[index + 1][1] if index + 1 < len(ordered) else end
        ranges.append((phase, start / 1e6, stop / 1e6))
    return ranges


def decorate_phases(ax, ranges, show_labels=False):
    for index, (phase, start, stop) in enumerate(ranges):
        ax.axvspan(start, stop, color=PHASE_COLORS[index % len(PHASE_COLORS)], zorder=0)
        if start > ranges[0][1]:
            ax.axvline(start, color="#888888", linestyle="--", linewidth=0.8, alpha=0.8)
        if show_labels and stop > start:
            ax.text(
                (start + stop) / 2,
                1.02,
                PHASE_LABELS.get(phase, phase),
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=9,
                color="#555555",
            )


def plot_metric(ax, datasets, metric, ylabel, smooth, ranges, show_phase_labels=False):
    decorate_phases(ax, ranges, show_labels=show_phase_labels)
    for method, records in datasets.items():
        style = METHODS[method]
        steps = np.asarray([item["global_step"] for item in records], dtype=np.float64) / 1e6
        raw = np.asarray([item[metric] for item in records], dtype=np.float64)
        smoothed = smooth_by_phase(records, metric, smooth)

        if smooth > 1:
            ax.plot(steps, raw, color=style["color"], linewidth=0.8, alpha=0.22)
        ax.plot(
            steps,
            smoothed,
            color=style["color"],
            linewidth=2.0,
            marker="o",
            markersize=2.2,
            markeredgewidth=0,
            label=style["label"],
        )

    ax.set_ylabel(ylabel)
    ax.set_xlabel("Global environment steps (M)")
    ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.55)
    ax.set_xlim(left=0)
    if metric in ("coverage", "collision", "out_range"):
        ax.set_ylim(-0.02, 1.02)


def save_combined(datasets, ranges, output_dir, smooth, dpi):
    fig, axes = plt.subplots(3, 2, figsize=(13, 12), constrained_layout=True)
    flat_axes = axes.ravel()
    for index, (metric, ylabel) in enumerate(METRICS):
        plot_metric(
            flat_axes[index], datasets, metric, ylabel, smooth, ranges,
            show_phase_labels=(index < 2),
        )
    flat_axes[-1].axis("off")

    handles, labels = flat_axes[0].get_legend_handles_labels()
    flat_axes[-1].legend(handles, labels, loc="center", frameon=False, fontsize=12)
    flat_axes[-1].text(
        0.5, 0.36,
        "Faint lines: raw evaluation means\nBold lines: phase-local moving average (window={})".format(smooth),
        ha="center", va="center", transform=flat_axes[-1].transAxes, color="#555555",
    )
    fig.suptitle("MAPPO Curriculum Comparison", fontsize=16)

    png_path = output_dir / "mappo_curriculum_comparison.png"
    pdf_path = output_dir / "mappo_curriculum_comparison.pdf"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def save_separate(datasets, ranges, output_dir, smooth, dpi):
    paths = []
    for metric, ylabel in METRICS:
        fig, ax = plt.subplots(figsize=(9, 5.2), constrained_layout=True)
        plot_metric(ax, datasets, metric, ylabel, smooth, ranges, show_phase_labels=True)
        ax.legend(loc="best", frameon=False)
        ax.set_title("MAPPO curriculum: {}".format(ylabel))
        png_path = output_dir / "{}.png".format(metric)
        pdf_path = output_dir / "{}.pdf".format(metric)
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
        fig.savefig(pdf_path, bbox_inches="tight")
        plt.close(fig)
        paths.extend((png_path, pdf_path))
    return paths


def main():
    args = parse_args()
    if args.smooth < 1:
        raise SystemExit("--smooth must be at least 1")

    baseline, baseline_path = load_curve(args.baseline, "baseline")
    ours, ours_path = load_curve(args.ours, "ours")
    datasets = {"baseline": baseline, "ours": ours}
    ranges = phase_ranges(baseline, ours)

    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    generated = list(save_combined(datasets, ranges, output_dir, args.smooth, args.dpi))
    if args.separate:
        generated.extend(save_separate(datasets, ranges, output_dir, args.smooth, args.dpi))

    print("Baseline CSV: {}".format(baseline_path))
    print("Ours CSV: {}".format(ours_path))
    print("Generated:")
    for path in generated:
        print("  {}".format(path))


if __name__ == "__main__":
    main()
