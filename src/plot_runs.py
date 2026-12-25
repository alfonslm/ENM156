"""
Plots the per-epoch numbers (losses, lr, validation scores) of one or more training
runs side by side, from each run's log.txt (its latest session only).

  .venv/bin/python src/plot_runs.py runs/a runs/b --out curves.png
"""
import argparse
import re
from pathlib import Path


# Matches numeric name=value pairs, including scientific notation.
VALUE_PATTERN = re.compile(
    r"([A-Za-z_][A-Za-z0-9_]*)="
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)

EPOCH_PATTERN = re.compile(r"\bepoch\s+(\d+)\b")

SESSION_PATTERN = re.compile(
    r"^\s*=====\s*(?:started at|continued from)\b",
    re.IGNORECASE
)


def parse_log(log_path: str | Path) -> dict[int, dict[str, float]]:
    """Parse only the latest training session."""
    epochs = {}

    with open(log_path, "r") as file:
        for line in file:
            # Reset when a new session starts.
            if SESSION_PATTERN.search(line):
                epochs = {}
                continue

            epoch_match = EPOCH_PATTERN.search(line)

            if not epoch_match:
                continue

            epoch = int(epoch_match.group(1))

            metrics = {
                name: float(value)
                for name, value in VALUE_PATTERN.findall(line)
            }

            epochs[epoch] = metrics

    return epochs


def plot_runs(runs: dict[str, dict[int, dict[str, float]]], output: str | Path | None = None) -> None:
    """Plot all metrics from all runs."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # Assign a consistent colour to each run.
    run_colors = {
        run_name: f"C{i}"
        for i, run_name in enumerate(runs)
    }

    # Create handles and labels for the shared legend
    handles = [
        Line2D([0], [0], color=color, label=name)
        for name, color in run_colors.items()
    ]
    labels = list(run_colors.keys())

    # Find all metrics that appear in at least one run.
    all_metrics = set()

    for epochs in runs.values():
        for metrics in epochs.values():
            all_metrics.update(metrics.keys())

    # Order the panels: train loss, learning rate, validation metrics, remaining metrics.
    ordered_metrics = []

    if "train_loss" in all_metrics:
        ordered_metrics.append("train_loss")

    if "lr" in all_metrics:
        ordered_metrics.append("lr")

    validation_metrics = sorted(
        metric for metric in all_metrics
        if metric.startswith("val_")
    )
    ordered_metrics.extend(validation_metrics)

    other_metrics = sorted(
        all_metrics - set(ordered_metrics) - {"lr"}
    )
    ordered_metrics.extend(other_metrics)

    if not ordered_metrics:
        print("No metrics found to plot.")
        return

    # Create a grid with two plots per row
    ncols = 2
    nrows = (len(ordered_metrics) + ncols - 1) // ncols

    fig = plt.figure(figsize=(14, 3 * nrows))

    # Divide the figure into a grid with three columns, the last one for the legend
    gs = fig.add_gridspec(
        nrows=nrows,
        ncols=3,
        width_ratios=[1, 1, 0.2]
    )

    axes = [
        fig.add_subplot(gs[i // 2, i % 2])
        for i in range(len(ordered_metrics))
    ]

    legend_ax = fig.add_subplot(gs[:, 2])
    legend_ax.axis("off")

    # Plot each metric in its own subplot.
    for ax, metric in zip(axes, ordered_metrics):
        for run_name, epochs in runs.items():
            x = []
            y = []

            for epoch in sorted(epochs):
                if metric in epochs[epoch]:
                    x.append(epoch)
                    y.append(epochs[epoch][metric])

            if x:
                ax.plot(x, y, label=run_name, color=run_colors[run_name])

        if metric == "lr":
            ax.set_yscale("log")

        ax.set_title(metric)
        ax.set_xlabel("epoch")
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)

    # Display legend in the dedicated right-hand column.
    legend = legend_ax.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0, 1),
        fontsize=7
    )

    fig.tight_layout(pad=2.0, h_pad=3.0, w_pad=3.0)

    if output:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150, bbox_inches="tight")
        print(f"Saved plot to {output}")
    else:
        plt.show()

    plt.close(fig)


def load_runs(paths: list[str] | list[Path]) -> dict[str, dict[int, dict[str, float]]]:
    """Load logs from individual run directories or parent directories."""
    runs = {}
    loaded_dirs = set()

    for path in paths:
        path = Path(path)

        if not path.is_dir():
            print(f"Warning: Directory not found: {path}")
            continue

        # If this directory contains log.txt, treat it as a single run.
        if (path / "log.txt").is_file():
            run_dirs = [path]
        else:
            # Otherwise, search recursively for training runs.
            run_dirs = [
                log.parent
                for log in path.rglob("log.txt")
            ]

        for run_dir in sorted(run_dirs):
            # Avoid loading the same run more than once.
            run_dir = run_dir.resolve()

            if run_dir in loaded_dirs:
                continue

            loaded_dirs.add(run_dir)

            log_path = run_dir / "log.txt"
            epochs = parse_log(log_path)

            if not epochs:
                print(f"Warning: No epoch data found in {log_path}")
                continue

            # Use the path relative to the current working directory as label.
            try:
                name = run_dir.relative_to(Path.cwd()).as_posix()
            except ValueError:
                name = run_dir.as_posix()

            runs[name] = epochs
            print(f"Loaded {len(epochs)} epochs (latest session) from {log_path}")

    return runs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare training metrics from multiple runs."
    )

    parser.add_argument(
        "run_dirs",
        nargs="+",
        help="One or more training run directories."
    )

    parser.add_argument(
        "--out",
        help="Save plot to a PNG file instead of displaying it."
    )

    args = parser.parse_args()

    runs = load_runs(args.run_dirs)

    if not runs:
        parser.error("No valid training logs found.")

    plot_runs(runs, args.out)


if __name__ == "__main__":
    main()

