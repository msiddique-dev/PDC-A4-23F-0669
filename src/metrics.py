"""Calculate metrics from verified serial and multiprocessing timings."""

import csv
from math import ceil, isfinite, log10
from pathlib import Path
from statistics import median


SIZES = (1_000_000, 10_000_000, 100_000_000)
WORKER_COUNTS = (1, 2, 4, 8)
RUNS = set(range(1, 6))
RESULTS = Path(__file__).resolve().parent.parent / "results"
RAW_COLUMNS = ("workload", "n", "p", "run", "time_sec")
METRIC_COLUMNS = (
    "workload", "n", "p", "serial_time_sec", "parallel_time_sec",
    "speedup", "efficiency", "cost_sec", "overhead_sec", "serial_fraction",
)


def read_medians(path):
    """Require exactly one positive, finite timing per configuration and run."""
    groups = {("sum_serial", n, 1): {} for n in SIZES}
    groups.update({("sum_parallel", n, p): {} for n in SIZES for p in WORKER_COUNTS})

    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.reader(source)
        if next(reader, []) != list(RAW_COLUMNS):
            raise ValueError(f"Expected CSV header: {','.join(RAW_COLUMNS)}")
        for line, row in enumerate(reader, start=2):
            try:
                workload, n, p, run, elapsed = row
                key = workload, int(n), int(p)
                run = int(run)
                elapsed = float(elapsed)
            except ValueError as error:
                raise ValueError(f"Invalid timing row at line {line}") from error
            if key not in groups or run not in RUNS or run in groups[key]:
                raise ValueError(f"Unexpected configuration or run at line {line}")
            if not isfinite(elapsed) or elapsed <= 0:
                raise ValueError(f"Timing at line {line} must be positive and finite")
            groups[key][run] = elapsed

    for key, runs in groups.items():
        if runs.keys() != RUNS:
            raise ValueError(f"Missing runs for {key}: {sorted(RUNS - runs.keys())}")
    return {key: median(runs.values()) for key, runs in groups.items()}


def calculate_metrics(serial_time, parallel_time, p):
    speedup = serial_time / parallel_time
    efficiency = speedup / p
    cost = p * parallel_time
    overhead = cost - serial_time
    fraction = None if p == 1 else (1 / speedup - 1 / p) / (1 - 1 / p)
    return speedup, efficiency, cost, overhead, fraction


def print_table(rows):
    print(
        f"{'Workload':<12} {'n':>11} {'p':>2} {'Ts (s)':>11} {'Tp (s)':>11} "
        f"{'Speedup':>9} {'Efficiency':>10} {'Cost (s)':>11} {'Overhead (s)':>12} "
        f"{'Serial frac.':>12}"
    )
    for workload, n, p, ts, tp, speedup, efficiency, cost, overhead, fraction in rows:
        fraction_text = "N/A" if fraction is None else f"{fraction:.6f}"
        print(
            f"{workload:<12} {n:>11,d} {p:>2} {ts:>11.9f} {tp:>11.9f} "
            f"{speedup:>9.6f} {efficiency:>10.6f} {cost:>11.9f} {overhead:>12.9f} "
            f"{fraction_text:>12}"
        )


def print_efficiency_estimates(rows):
    target = 0.6
    efficiency = {(row[1], row[2]): row[6] for row in rows}
    print("\nBonus: input size for efficiency >= 0.6 as p doubles")
    print("Method: interpolate efficiency linearly against log10(n) only across a measured crossing.")
    print("With three measured sizes, crossings are approximate. No extrapolation beyond measured sizes.")
    for p in WORKER_COUNTS[1:]:
        first_passing = next((i for i, n in enumerate(SIZES) if efficiency[n, p] >= target), None)
        if first_passing is None:
            best_n = max(SIZES, key=lambda n: efficiency[n, p])
            print(f"p={p}: no measured size met the target. Best measured E={efficiency[best_n, p]:.3f} "
                  f"at n={best_n:,}. No reliable estimate.")
        elif first_passing == 0:
            print(f"p={p}: smallest tested size n={SIZES[0]:,} met the target. "
                  "The threshold below that size is unknown.")
        else:
            lo, hi = SIZES[first_passing - 1:first_passing + 1]
            e_lo, e_hi = efficiency[lo, p], efficiency[hi, p]
            weight = (target - e_lo) / (e_hi - e_lo)
            estimate = ceil(10 ** (log10(lo) + weight * (log10(hi) - log10(lo))))
            print(f"p={p}: estimated n≈{estimate:.1e}, bracketed by measured "
                  f"n={lo:,} (E={e_lo:.3f}) and n={hi:,} (E={e_hi:.3f}).")


def main(results_dir=RESULTS):
    medians = read_medians(results_dir / "raw_timings.csv")
    rows = []
    for n in SIZES:
        ts = medians["sum_serial", n, 1]
        for p in WORKER_COUNTS:
            tp = medians["sum_parallel", n, p]
            rows.append(("sum_parallel", n, p, ts, tp, *calculate_metrics(ts, tp, p)))

    with (results_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(METRIC_COLUMNS)
        writer.writerows(rows)

    print_table(rows)
    print_efficiency_estimates(rows)
    print(f"\nSaved {len(rows)} configurations to results/metrics.csv.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, csv.Error) as error:
        raise SystemExit(f"Metrics error: {error}") from error
