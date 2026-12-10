# GPU-Accelerated Monte Carlo Value-at-Risk (VaR)

**Author:** Pranav Rayabharapu
**Course:** GPU Programming Specialization — Course 4, CUDA Advanced Libraries (Johns Hopkins University, via Coursera)
**Assignment:** GPU Specialization Capstone Project

## What this project does

This project estimates the market risk of a multi-asset portfolio using a
Monte Carlo simulation that runs on the GPU. It simulates one million possible
one-day outcomes for a five-asset portfolio, builds the distribution of
portfolio profit and loss (P&L), and reports:

- **VaR 95% and VaR 99%** — the loss that is only exceeded with 5% / 1% probability.
- **CVaR (Expected Shortfall) 95% and 99%** — the average loss in the tail beyond VaR.
- The mean and standard deviation of the simulated P&L distribution.
- A **GPU vs CPU speedup** comparison against a serial CPU reference implementation.

Value-at-Risk is a standard risk measure used by banks and asset managers, so
this is a realistic, applicable use of GPU computing in finance.

## Method

1. Each asset has an expected daily return `mu`, a daily volatility `sigma`,
   and the assets are linked by a correlation matrix.
2. The correlation matrix is factorised on the host with a Cholesky
   decomposition, `Corr = L * L^T`.
3. On the GPU, one thread simulates one Monte Carlo path: it draws five
   independent standard normals with **cuRAND** (Philox4x32-10 generator),
   correlates them with the Cholesky factor `L`, and computes the portfolio
   return `r = sum_i w_i * (mu_i + sigma_i * z_i)`.
4. The one million P&L values are sorted on the device with **Thrust**, and
   the VaR / CVaR percentiles are read off the sorted distribution.
5. A serial CPU implementation of the same simulation is run for correctness
   checking and for the speedup comparison.

Libraries used: CUDA runtime, **cuRAND**, **Thrust**. The program also works in
a CPU-only mode (`--cpu`) so the mathematics can be verified on machines
without a GPU.

## Repository layout

```
.
├── README.md                 — this file
├── Makefile                  — builds the GPU binary (nvcc) and the CPU-only binary (g++)
├── src/
│   └── monte_carlo_var.cu    — the whole simulation (GPU kernels + CPU reference)
├── results/
│   ├── var_results.csv       — VaR / CVaR numbers from the verified run
│   └── run_log.txt           — console output of the verified GPU run
└── .github/workflows/ci.yml  — GitHub Actions: builds with nvcc and runs --verify
```

## Requirements

- NVIDIA GPU with compute capability 7.5 or newer
- CUDA Toolkit 12.x or 13.x (`nvcc`) and a C++17 compiler
- For the CPU-only build: just `g++`

## Build and run

```bash
# GPU build (needs the CUDA Toolkit)
make

# Run one million paths on the GPU (default seed 42)
./monte_carlo_var

# Run with 5 million paths and a different seed
./monte_carlo_var 5000000 123

# CPU-only run (no GPU needed)
./monte_carlo_var --cpu

# Self-check: compares the GPU and CPU statistics and reports PASS / FAIL
./monte_carlo_var 200000 --verify

# CPU-only build with g++ (no CUDA Toolkit needed)
make cpu
./monte_carlo_var_cpu 200000 --verify
```

Results are printed to the console and written to `results/var_results.csv`.

## Verified results

Verified on 2026-12-10 on an NVIDIA Tesla T4 GPU (Google Colab, CUDA 13.0),
with 1,000,000 paths and seed 42. The full output is in
`results/run_log.txt` and the numbers are in `results/var_results.csv`:

- GPU: VaR 95% = $14,772.26, VaR 99% = $21,019.41, CVaR 95% = $18,594.50,
  CVaR 99% = $24,089.49, mean P&L = $372.51, stddev = $9,202.82,
  kernel time = 1.10 ms.
- CPU reference: VaR 95% = $14,764.82, VaR 99% = $21,043.66,
  CVaR 95% = $18,602.80, CVaR 99% = $24,164.44, time = 130.92 ms.
- Speedup (CPU time / GPU kernel time): 118.8x. GPU vs CPU agreement:
  VaR 95% within 0.05%, VaR 99% within 0.12% — VERIFICATION: PASS.

## Presentation video

A 5–10 minute presentation and demonstration of this project is available
as a release asset on this repository (see Releases).

## License

MIT — see `LICENSE`.
