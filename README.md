# Parallel Performance Analyzer

**Student roll number:** 23F-0669

**Selected workload:** Option 1 — Sum of n numbers

This Parallel and Distributed Computing assignment compares single-threaded NumPy with Python multiprocessing on the same summation workload. It measures how input size and process count affect runtime, speedup, efficiency, and overhead. Questions 1 and 2 contain six C programs that demonstrate MPI point-to-point communication and collectives.

## Benchmark machine

| Item | Recorded specification |
|---|---|
| CPU | Intel Core i7-8650U @ 1.90 GHz |
| CPU topology | 4 physical cores, 8 logical processors, all 8 visible and available to WSL |
| WSL RAM | 3.75 GiB total, 1.69 GiB available at inspection |
| Windows RAM | 7.85 GiB visible, 0.95 GiB free at inspection |
| OS | Ubuntu 24.04.4 LTS on WSL 2, kernel `6.6.87.2-microsoft-standard-WSL2`, Windows 11 Home host (build 26200) |
| Toolchain | Python 3.12.3, NumPy 2.5.5, Matplotlib 3.11.2, GCC 13.3.0, Open MPI 4.1.6 |

Python's standard library provides multiprocessing, CSV handling, and timing. NumPy performs the reductions and Matplotlib generates the figures with its noninteractive Agg backend. The pinned environment is listed in `requirements.txt`.

## Repository structure

```text
PDC-A4-23F-0669/
├── Question1/      # chain.c, ring.c, exchange.c
├── Question2/      # array_sum.c, prime_count.c, matrix_vector.c
├── src/            # main.py, metrics.py, plot.py
├── results/        # raw_timings.csv, metrics.csv, metrics_terminal.txt
├── figures/        # Four individual PNGs and the dashboard
├── screenshots/    # MPI execution evidence
├── README.md
├── requirements.txt
└── .gitignore
```

## Setup and run on Ubuntu or WSL 2

From the repository root in an Ubuntu terminal, install any missing prerequisites and set up the virtual environment.

```bash
sudo apt update
sudo apt install python3 python3-venv gcc openmpi-bin libopenmpi-dev
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the complete benchmark, metrics calculation, and plotting pipeline with one command.

```bash
python src/main.py
```

Each successful run replaces the CSVs, metrics terminal report, and figures with outputs from that run. The results and analysis below describe the benchmark snapshot committed with this README. Run in a separate checkout to preserve that snapshot while collecting new timings. To recalculate only the metrics or redraw only the figures from existing CSVs, run `python src/metrics.py` or `python src/plot.py`, respectively.

## Implementation and benchmark methodology

The serial baseline uses one NumPy integer reduction on an array containing the integers from 1 through `n`. The parallel version uses the same values and assigns contiguous slices to multiprocessing tasks. It distributes remainder elements one each to the first slices. Forked workers inherit the read-only array and receive only slice bounds. The parent adds the returned partial sums. The input is allocated once per size as `int32`, and each reduction uses an `int64` accumulator. The formula `n*(n+1)//2` verifies each answer.

The program checks an 11-element input first, then benchmarks `n = 1,000,000`, `10,000,000`, and `100,000,000`. It runs five independent serial measurements per size and five multiprocessing measurements per size and process count, with `p = 1, 2, 4, 8`. Configurations run sequentially. The raw CSV records 15 serial samples as `sum_serial` and 60 multiprocessing samples as `sum_parallel`, including the separate one-worker case. Metrics use the median of each five-run group.

Timing uses `time.perf_counter()`. The serial interval covers the array reduction. The parallel interval covers task dispatch, the worker reductions, returning the partial sums, and adding them in the parent. Array setup, correctness checks, and worker pool creation and shutdown are outside the timed intervals. Each configuration reuses its pool for all five runs.

## Performance metrics

`Ts` is the serial median for the same size, and `Tp` is the multiprocessing median at the given process count.

| Metric | Formula | Meaning |
|---|---|---|
| Speedup | `S = Ts / Tp` | Serial runtime divided by parallel runtime |
| Efficiency | `E = S / p` | Fraction of ideal linear speedup achieved |
| Cost | `C = p * Tp` | Parallel elapsed time multiplied by process count, in seconds |
| Total overhead | `To = p * Tp - Ts` | Extra cost relative to the serial baseline, in seconds |
| Amdahl estimated serial fraction | `f = (1/S - 1/p) / (1 - 1/p)` | Model-based estimate, undefined at `p = 1` |

## Measured results

```text
Workload               n  p      Ts (s)      Tp (s)   Speedup Efficiency    Cost (s) Overhead (s) Serial frac.
sum_parallel   1,000,000  1 0.000991250 0.001917500  0.516949   0.516949 0.001917500  0.000926250          N/A
sum_parallel   1,000,000  2 0.000991250 0.002002000  0.495130   0.247565 0.004004000  0.003012750     3.039344
sum_parallel   1,000,000  4 0.000991250 0.001676133  0.591391   0.147848 0.006704532  0.005713282     1.921238
sum_parallel   1,000,000  8 0.000991250 0.001614492  0.613970   0.076746 0.012915936  0.011924686     1.718564
sum_parallel  10,000,000  1 0.007186617 0.009030559  0.795811   0.795811 0.009030559  0.001843942          N/A
sum_parallel  10,000,000  2 0.007186617 0.005810458  1.236842   0.618421 0.011620916  0.004434299     0.617022
sum_parallel  10,000,000  4 0.007186617 0.004775658  1.504843   0.376211 0.019102632  0.011916015     0.552695
sum_parallel  10,000,000  8 0.007186617 0.004596259  1.563580   0.195447 0.036770072  0.029583455     0.588066
sum_parallel 100,000,000  1 0.064769568 0.065205672  0.993312   0.993312 0.065205672  0.000436104          N/A
sum_parallel 100,000,000  2 0.064769568 0.039695026  1.631680   0.815840 0.079390052  0.014620484     0.225731
sum_parallel 100,000,000  4 0.064769568 0.033282589  1.946050   0.486512 0.133130356  0.068360788     0.351815
sum_parallel 100,000,000  8 0.064769568 0.027959859  2.316520   0.289565 0.223678872  0.158909304     0.350494
```

## Figures

![Parallel execution time by process count](figures/execution_time.png)

![Measured and ideal speedup by process count](figures/speedup.png)

![Efficiency by process count with the 0.6 target](figures/efficiency.png)

![Total overhead by process count](figures/overhead.png)

![Performance dashboard with all four plots](figures/dashboard.png)

## Analysis

At one million elements, the serial median was 0.991 ms and every multiprocessing run group had a higher median. Even the fastest parallel configuration, at eight workers, took 1.614 ms. The timed parallel path includes sending index ranges to workers, scheduling the tasks, returning partial sums, and adding them. For a reduction that finishes in under a millisecond on one core, these operations are a plausible explanation for the slowdown. Pool creation and shutdown were excluded, so short jobs that create a pool for every call may face additional costs beyond those shown here.

At ten million elements, two or more workers reduced elapsed time below the serial median. At one hundred million, eight workers finished in 27.960 ms versus 64.770 ms for the serial baseline, a speedup of 2.317 against the ideal of 8. The larger inputs give workers more arithmetic and array reads per dispatched task, making it easier to amortize the communication and scheduling costs. The measured curves still rise much more slowly than the ideal line. The CPU has four physical cores and eight logical processors, so the eight-worker case can share execution resources within a core. Concurrent scans also compete for memory bandwidth. These are plausible limits for this workload, although the benchmark did not measure hardware counters or isolate the sources of overhead.

Efficiency decreased as the process count increased at every measured size. At one hundred million elements, two workers delivered 81.6% efficiency and finished in 39.695 ms. Eight workers finished sooner but delivered 29.0% efficiency. The corresponding total overhead rose from 0.014620 s with two workers to 0.158909 s with eight. The best choice therefore depends on whether the goal is shortest elapsed time or better use of worker resources. Total overhead increased with process count for all tested sizes, even when the median runtime decreased.

Amdahl's formula gave an estimated serial fraction above 1 for the one-million-element cases with two, four, and eight workers. A physical fraction lies between zero and one. Those results arise because the multiprocessing runs were slower than the independent serial baseline, and a fixed serial fraction alone cannot explain that slowdown. At one hundred million elements, estimates varied from about 0.226 to 0.352 across the multiworker runs. The variation is consistent with process-count-dependent overhead or resource contention, so the estimates describe the measured scaling rather than a fixed property of the summation code. At one worker, the formula has a zero denominator and the table shows N/A.

## Bonus efficiency estimate

For two workers, measured efficiency rose from 0.248 at one million elements to 0.618 at ten million. Interpolating efficiency linearly against the logarithm of input size between those measurements places the 0.6 crossing at approximately 8.9 million elements. This is an estimate from two measured endpoints, and a finer sweep would be needed to locate the crossing more precisely. The best measured four- and eight-worker efficiencies were 0.487 and 0.290, both at one hundred million elements. There is no measured crossing for either case, so the data do not support extrapolating a required size.

## Compile and run Questions 1 and 2

From the repository root, compile the six MPI programs.

```bash
mkdir -p build
mpicc -Wall -Wextra Question1/chain.c -o build/chain
mpicc -Wall -Wextra Question1/ring.c -o build/ring
mpicc -Wall -Wextra Question1/exchange.c -o build/exchange
mpicc -Wall -Wextra Question2/array_sum.c -o build/array_sum
mpicc -Wall -Wextra Question2/prime_count.c -o build/prime_count
mpicc -Wall -Wextra Question2/matrix_vector.c -o build/matrix_vector
```

Run the required process counts. The six-process ring commands permit oversubscription because the benchmark machine's default Open MPI configuration offered fewer than six slots.

```bash
# Question 1A
mpirun -np 4 ./build/chain

# Question 1B
mpirun -np 4 ./build/ring blocking
mpirun -np 4 ./build/ring nonblocking
mpirun --oversubscribe -np 6 ./build/ring blocking
mpirun --oversubscribe -np 6 ./build/ring nonblocking

# Question 1C
mpirun -np 3 ./build/exchange

# Question 2A
mpirun -np 1 ./build/array_sum
mpirun -np 2 ./build/array_sum
mpirun -np 4 ./build/array_sum

# Question 2B
mpirun -np 4 ./build/prime_count 2 100000

# Question 2C
mpirun -np 2 ./build/matrix_vector
mpirun -np 4 ./build/matrix_vector
```
