"""Compare a result CSV with the hand labels: table and figures in the format of Table I and Figs. 5 and 6 of the paper.

The figures use the axis ranges of the paper."""
import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

LABELED_FRAMES = 130  # the paper evaluates the first 130 labeled frames

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm",
                     "text.usetex": shutil.which("latex") is not None})


def load(results, labels):
    """Estimates and labels of the labeled frames in `results`; rows: x [cm], y [cm], heading [deg]."""
    with open(results) as file:
        rows = {int(row["frame"]): [float(row[key]) for key in ("x_cm", "y_cm", "heading_deg")]
                for row in csv.DictReader(file)}
    estimates, truth = [], []
    for path in sorted(Path(labels).glob("*.json"), key=lambda p: int(p.stem))[:LABELED_FRAMES]:
        if int(path.stem) in rows:
            label = json.loads(path.read_text())
            (x1, y1), (x2, y2) = label["points"][:2]  # square corners along the grid's x direction
            heading = (np.degrees(np.arctan2(y2 - y1, x2 - x1)) + 90) % 360  # rotation + 90 as in run.py
            truth.append([*label["world_coords"]["point4_world"], heading])
            estimates.append(rows[int(path.stem)])
    return np.array(estimates).T, np.array(truth).T


def print_table(errors):
    print(f"{'':14}{'Bias':>7}{'MAE':>7}{'95th':>7}{'99th':>7}{'Max':>7}")
    for name, error in errors.items():
        size = np.abs(error)
        row = error.mean(), size.mean(), np.percentile(size, 95), np.percentile(size, 99), size.max()
        print(f"{name:14}" + "".join(f"{value:7.2f}" for value in row))


def frame_legend(legend):
    legend.get_frame().set_edgecolor("black")
    legend.get_frame().set_linewidth(1)


def plot_trajectory(estimates, truth, path, size=16):
    fig, ax = plt.subplots(figsize=(6.3, 4))
    ax.plot(truth[0], truth[1], color="black", linewidth=3, label="Labeled")
    ax.plot(estimates[0], estimates[1], color="red", linewidth=3, linestyle=":", label="GG")
    ax.set_xlabel("X (cm)", fontsize=size)
    ax.set_ylabel("Y (cm)", fontsize=size)
    ax.tick_params(axis="both", labelsize=size, width=2)
    ax.axis("equal")
    ax.set_yticks((100, 150, 200))
    frame_legend(ax.legend(fontsize=size - 2, loc="upper left", framealpha=0.6))
    ax.grid()
    fig.tight_layout()
    fig.savefig(path)


def plot_errors(dx, dy, dtheta, path, size=24):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(dx, color="darkblue", linewidth=3, label="$x$")
    ax.plot(dy, color="red", linewidth=3, label="$y$")
    ax.set_xlabel("Time step", fontsize=size)
    ax.set_ylabel("Pos. error (mm)", fontsize=size)
    ax.tick_params(axis="both", labelsize=size, width=2)
    ax.set_ylim(-6.7, 6.7)
    ax.set_yticks([-5, 0, 5])
    ax.grid(True)
    heading = ax.twinx()
    heading.plot(dtheta, color="black", linewidth=3, label=r"$\theta$")
    heading.set_ylabel("Heading error (deg)", fontsize=size)
    heading.tick_params(axis="y", labelsize=size, width=2)
    heading.set_ylim(-2.01, 2.01)
    heading.set_yticks([-1.5, 0, 1.5])
    handles = ax.get_legend_handles_labels()[0] + heading.get_legend_handles_labels()[0]
    heading.legend(handles=handles, loc="upper left", fontsize=size - 4)
    fig.tight_layout()
    fig.savefig(path)


def plot_cdfs(dx, dy, dtheta, path, size=24):
    fig, ax = plt.subplots(figsize=(8, 4))
    for error, color, label in ((dx, "darkblue", "$x$"), (dy, "red", "$y$"), (dtheta, "black", r"$\theta$")):
        values = np.sort(np.abs(error))
        cdf = np.arange(1, len(values) + 1) / len(values)
        ax.plot(values, cdf, color=color, linewidth=3, label=label)
    ax.set_xlabel("Error (mm / deg)", fontsize=size)
    ax.set_ylabel("Probability", fontsize=size)
    plt.setp(ax.get_xticklabels() + ax.get_yticklabels(), fontsize=size - 2)  # tick_params would change the ticks
    frame_legend(ax.legend(fontsize=size - 2, loc="lower right", framealpha=0.6))
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", default="results/gg.csv",
                        help="CSV written by run.py (default: results/gg.csv)")
    parser.add_argument("--labels", default="data/labels", metavar="DIR",
                        help=f"folder with the label files (only the first {LABELED_FRAMES} are used)")
    parser.add_argument("--out", type=Path, metavar="DIR",
                        help="folder for the figures (default: the CSV path without .csv)")
    args = parser.parse_args()

    estimates, truth = load(args.results, args.labels)
    if not estimates.size:
        parser.error(f"none of the first {LABELED_FRAMES} labels in {args.labels} matches a frame in "
                     f"{args.results}")
    dx, dy, dtheta = (estimates - truth) * [[10], [10], [1]]  # errors in mm, mm, deg
    dtheta -= 360 * np.round(dtheta / 360)  # estimate 359.9 deg, label 0.1 deg: error -0.2 deg
    print_table({"x [mm]": dx, "y [mm]": dy, "heading [deg]": dtheta})
    out = args.out or Path(args.results).with_suffix("")
    if out.is_file():
        parser.error(f"{out} is a file, not a folder for the figures")
    out.mkdir(parents=True, exist_ok=True)
    plot_trajectory(estimates, truth, out / "fig5_trajectory.pdf")
    plot_errors(dx, dy, dtheta, out / "fig6a_errors.pdf")
    plot_cdfs(dx, dy, dtheta, out / "fig6b_cdfs.pdf")
    print(f"{len(dx)} labeled frames, figures written to {out}/")


if __name__ == "__main__":
    main()
