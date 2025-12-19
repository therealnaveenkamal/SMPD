# StableMatch-PD

**Stable-Matching Scheduler for Prefill-Decode Disaggregation in LLM Serving.**

This repository implements a simulation of the "StableMatch-PD" scheduler proposed for optimizing LLM serving tail latencies. It aims to solve Head-of-Line (HoL) blocking in continuous batching by using a windowed **Gale-Shapley** algorithm to match requests to resources based on accurate cost modeling.

## Features
- **Realistic A100 Simulation**: Models 2x NVIDIA A100-80GB GPUs with Roofline performance (Compute-Bound Prefill, Memory-Bound Decode).
- **StableMatch Scheduler**: Game-theoretic matching to optimize global system state.
- **Comparisons**: Benchmarks against First-In-First-Out (FIFO) baseline under Mixed and Burst workloads.

## Setup
No special hardware is required. The simulation runs on CPU.

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the experiments:
   ```bash
   python3 experiments/run_experiments.py
   ```
   This generates workload traces, runs the simulation, and saves metrics to `results/`.

## Results
The following results demonstrate the performance on a simulated 2x A100 cluster under high load (25 req/s).

### Time-to-First-Token (TTFT) CDF
StableMatch minimizes queueing for short tasks, significantly improving the tail latency (p99).

![TTFT CDF](results/ttft_cdf.png)

### 95th Percentile Latency
Comparison of p95 TTFT across different scenarios.

![TTFT Bar](results/ttft_bar.png)

## Directory Structure
- `src/`: Core logic (`scheduler.py`, `simulator.py`, `predictors.py`).
- `experiments/`: Execution scripts.
- `results/`: Output data and graphs.

## Authors
Naveenraj Kamalakannan (nk3940)
NYU Tandon School of Engineering
