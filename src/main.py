"""Benchmark serial NumPy and multiprocessing sums under Ubuntu WSL.

Each size uses one int32 array inherited by forked workers. Timings exclude
array setup, pool creation and shutdown, and correctness checks. Parallel
timings include task dispatch, worker sums, result collection, and the final
addition of partial sums.
"""

import csv
import multiprocessing as mp
import time
from contextlib import redirect_stdout
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np


SIZES = (1_000_000, 10_000_000, 100_000_000)
WORKER_COUNTS = (1, 2, 4, 8)
REPEATS = 5
ROOT = Path(__file__).resolve().parent.parent
_worker_values = None


def set_worker_input(values):
    """Keep a reference to the input array inherited through fork."""
    global _worker_values
    _worker_values = values


def sum_range(bounds):
    start, stop = bounds
    return int(_worker_values[start:stop].sum(dtype=np.int64))


def split_ranges(n, workers):
    """Divide n indices into contiguous slices, giving early workers the extras."""
    chunk, remainder = divmod(n, workers)
    ranges = []
    start = 0
    for rank in range(workers):
        stop = start + chunk + (rank < remainder)
        ranges.append((start, stop))
        start = stop
    return ranges


def serial_sum(values):
    return int(values.sum(dtype=np.int64))


def parallel_sum(pool, ranges):
    return sum(pool.map(sum_range, ranges, chunksize=1))


def verify_sum(n, result):
    expected = n * (n + 1) // 2
    if result != expected:
        raise ValueError(f"Incorrect sum for n={n}: got {result}, expected {expected}")


def check_small_input(context):
    n = 11
    values = np.arange(1, n + 1, dtype=np.int32)
    verify_sum(n, serial_sum(values))
    for workers in WORKER_COUNTS:
        ranges = split_ranges(n, workers)
        with context.Pool(workers, initializer=set_worker_input, initargs=(values,)) as pool:
            verify_sum(n, parallel_sum(pool, ranges))
    print("Small correctness check passed for serial and all worker counts.", flush=True)


def measure(workload, n, workers, sum_function, *args):
    measurements = []
    for run in range(1, REPEATS + 1):
        start = time.perf_counter()
        result = sum_function(*args)
        elapsed = time.perf_counter() - start
        verify_sum(n, result)
        if elapsed <= 0:
            raise RuntimeError(f"Nonpositive measurement for {workload}, n={n}, p={workers}")
        measurements.append((workload, n, workers, run, elapsed))

    median_time = median(row[-1] for row in measurements)
    print(f"{workload:<12} {n:>10,d} {workers:>3} {median_time:>14.9f}", flush=True)
    return measurements


def benchmark(result_path):
    # Fork shares the input pages with workers as long as nobody writes to them.
    context = mp.get_context("fork")
    check_small_input(context)
    print(f"{'Workload':<12} {'n':>10} {'p':>3} {'Median (s)':>14}", flush=True)
    measurements = []

    for n in SIZES:
        values = np.arange(1, n + 1, dtype=np.int32)
        values.flags.writeable = False
        # Both the independent serial baseline and the one-worker pool use p=1.
        # The workload column distinguishes their measurements.
        measurements.extend(measure("sum_serial", n, 1, serial_sum, values))

        for workers in WORKER_COUNTS:
            ranges = split_ranges(n, workers)
            with context.Pool(workers, initializer=set_worker_input, initargs=(values,)) as pool:
                measurements.extend(measure("sum_parallel", n, workers, parallel_sum, pool, ranges))

        # Release pool references and the array before allocating the next size.
        del pool, values

    with result_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(("workload", "n", "p", "run", "time_sec"))
        writer.writerows(measurements)
    print(f"Collected {len(measurements)} verified timings.")


def main():
    import metrics

    # Keep existing outputs available until all three stages succeed.
    with TemporaryDirectory(dir=ROOT) as directory:
        staging = Path(directory)
        results = staging / "results"
        results.mkdir()
        benchmark(results / "raw_timings.csv")

        report = results / "metrics_terminal.txt"
        with report.open("w", encoding="utf-8") as output, redirect_stdout(output):
            metrics.main(results)
        print(report.read_text(encoding="utf-8"), end="", flush=True)

        # Load Matplotlib after the last worker pool has closed.
        import plot

        plot.main(staging)
        for name in ("results", "figures"):
            destination = ROOT / name
            destination.mkdir(exist_ok=True)
            for artifact in (staging / name).iterdir():
                artifact.replace(destination / artifact.name)
    print("Pipeline complete. Outputs are in results/ and figures/.")


if __name__ == "__main__":
    main()
