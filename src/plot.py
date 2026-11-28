"""Generate the Question 3C figures from the existing metrics CSV."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
PROCESSES = (1, 2, 4, 8)
SIZE_STYLES = {
    1_000_000: ("#0072B2", "o"),
    10_000_000: ("#D55E00", "s"),
    100_000_000: ("#009E73", "^"),
}
PLOTS = (
    ("execution_time.png", "Parallel execution time", "Parallel execution time (s)", "parallel_time_sec"),
    ("speedup.png", "Speedup", "Speedup (dimensionless)", "speedup"),
    ("efficiency.png", "Efficiency", "Efficiency (dimensionless)", "efficiency"),
    ("overhead.png", "Total overhead", "Total overhead (s)", "overhead_sec"),
)


def read_metrics(path):
    with path.open(newline="", encoding="utf-8") as source:
        return {(int(row["n"]), int(row["p"])): row for row in csv.DictReader(source)}


def draw_plot(ax, metrics, title, ylabel, column):
    plotted_values = []
    for n, (color, marker) in SIZE_STYLES.items():
        values = [float(metrics[n, p][column]) for p in PROCESSES]
        plotted_values.extend(values)
        ax.plot(PROCESSES, values, color=color, marker=marker, linewidth=2,
                label=f"n = {n:,}")

    if column == "speedup":
        ax.plot(PROCESSES, PROCESSES, "--", color="#555555", label="Ideal speedup (S = p)")
    elif column == "efficiency":
        ax.axhline(0.6, linestyle="--", color="#555555", label="Efficiency target (0.6)")

    ax.set_xticks(PROCESSES)
    # Keep small positive times visible. Use a linear scale if overhead includes
    # any zero or negative values, so those measurements stay visible too.
    if column in ("parallel_time_sec", "overhead_sec") and min(plotted_values) > 0:
        ax.set_yscale("log")

    ax.set(title=title, xlabel="Number of processes (p)", ylabel=ylabel)
    ax.grid(True, color="#d9d9d9", linewidth=0.7)
    ax.set_axisbelow(True)
    legend_location = "center right" if column == "parallel_time_sec" else "best"
    ax.legend(loc=legend_location, fontsize=9, framealpha=1)


def main(root=ROOT):
    metrics = read_metrics(root / "results" / "metrics.csv")
    figures_dir = root / "figures"
    figures_dir.mkdir(exist_ok=True)

    dashboard, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    dashboard.suptitle("Parallel array sum performance", fontsize=17)
    for (filename, title, ylabel, column), dashboard_ax in zip(PLOTS, axes.flat, strict=True):
        figure, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        draw_plot(ax, metrics, title, ylabel, column)
        draw_plot(dashboard_ax, metrics, title, ylabel, column)
        figure.savefig(figures_dir / filename, dpi=300)
        plt.close(figure)
        print(f"Saved figures/{filename}")

    dashboard.savefig(figures_dir / "dashboard.png", dpi=300)
    plt.close(dashboard)
    print("Saved figures/dashboard.png")


if __name__ == "__main__":
    main()
