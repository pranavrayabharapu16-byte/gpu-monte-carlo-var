// monte_carlo_var.cu
//
// GPU-accelerated Monte Carlo Value-at-Risk (VaR) for a multi-asset portfolio.
//
// Author: Pranav Rayabharapu
// GPU Programming Specialization, Course 4 (CUDA Advanced Libraries) - Capstone
//
// What it does:
//   Simulates N possible one-day outcomes for a 5-asset portfolio, builds the
//   distribution of portfolio profit and loss (P&L), and reports VaR 95%,
//   VaR 99%, CVaR (Expected Shortfall) 95% / 99%, the mean and standard
//   deviation of the P&L distribution, and the GPU vs CPU speedup.
//
// Method:
//   * Each asset has an expected daily return mu, a daily volatility sigma,
//     and the assets are linked by a correlation matrix.
//   * The correlation matrix is factorised on the host (Cholesky, Corr = L L^T).
//   * On the GPU, one thread simulates one Monte Carlo path: it draws five
//     independent standard normals with cuRAND (Philox4x32-10), correlates
//     them with L, and computes the portfolio return.
//   * The P&L values are sorted on the device with Thrust; VaR / CVaR are
//     read off the sorted distribution.
//   * A serial CPU implementation of the same simulation is run for
//     correctness checking and for the speedup comparison.
//
// The same source also builds with plain g++ (no CUDA Toolkit): the CUDA
// parts are guarded by __CUDACC__ and the CPU reference path runs instead.
//
// Usage:
//   ./monte_carlo_var [num_paths] [seed] [--cpu] [--verify]
//     num_paths : Monte Carlo paths, default 1000000
//     seed      : RNG seed, default 42
//     --cpu     : force the CPU-only path even when a GPU is present
//     --verify  : run GPU and CPU and compare the statistics (PASS / FAIL)
//
// Results are printed to stdout and written to results/var_results.csv.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#endif

#define N_ASSETS 5
#define PORTFOLIO_VALUE 1000000.0f  // portfolio value in dollars

// ---------------------------------------------------------------------------
// Portfolio definition (illustrative five-asset portfolio).
// ---------------------------------------------------------------------------
static const char* kAssetNames[N_ASSETS] = {
    "US large-cap equity", "International equity", "Government bonds",
    "Corporate bonds", "Commodities"};
static const float kWeights[N_ASSETS] = {0.30f, 0.25f, 0.20f, 0.15f, 0.10f};
static const float kMu[N_ASSETS] = {0.0004f, 0.0003f, 0.0005f, 0.0002f,
                                     0.0006f};  // expected daily return
static const float kSigma[N_ASSETS] = {0.012f, 0.018f, 0.010f, 0.022f,
                                       0.015f};  // daily volatility
// Correlation matrix. Strictly diagonally dominant, hence positive definite,
// so the Cholesky decomposition below always succeeds.
static const float kCorr[N_ASSETS][N_ASSETS] = {
    {1.00f, 0.35f, 0.20f, 0.10f, 0.25f},
    {0.35f, 1.00f, 0.15f, 0.25f, 0.15f},
    {0.20f, 0.15f, 1.00f, 0.05f, 0.10f},
    {0.10f, 0.25f, 0.05f, 1.00f, 0.15f},
    {0.25f, 0.15f, 0.10f, 0.15f, 1.00f}};

// Cholesky decomposition of the correlation matrix: Corr = L * L^T.
// Returns false if the matrix is not positive definite.
static bool cholesky(const float a[N_ASSETS][N_ASSETS],
                     float l[N_ASSETS][N_ASSETS]) {
  for (int i = 0; i < N_ASSETS; ++i)
    for (int j = 0; j < N_ASSETS; ++j) l[i][j] = 0.0f;
  for (int i = 0; i < N_ASSETS; ++i) {
    for (int j = 0; j <= i; ++j) {
      float s = a[i][j];
      for (int k = 0; k < j; ++k) s -= l[i][k] * l[j][k];
      if (i == j) {
        if (s <= 0.0f) return false;
        l[i][j] = std::sqrt(s);
      } else {
        l[i][j] = s / l[j][j];
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// CPU reference implementation (serial, same mathematics as the GPU path).
// ---------------------------------------------------------------------------
static void run_cpu(long n, unsigned long long seed,
                    const float l[N_ASSETS][N_ASSETS],
                    std::vector<float>& pnl) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  pnl.resize((size_t)n);
  for (long i = 0; i < n; ++i) {
    float z[N_ASSETS];
    for (int a = 0; a < N_ASSETS; ++a) z[a] = nd(rng);
    float cz[N_ASSETS] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int r = 0; r < N_ASSETS; ++r)
      for (int c = 0; c <= r; ++c) cz[r] += l[r][c] * z[c];
    float ret = 0.0f;
    for (int a = 0; a < N_ASSETS; ++a)
      ret += kWeights[a] * (kMu[a] + kSigma[a] * cz[a]);
    pnl[(size_t)i] = PORTFOLIO_VALUE * ret;
  }
}

#ifdef __CUDACC__
// ---------------------------------------------------------------------------
// GPU implementation (cuRAND + Thrust).
// ---------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    cudaError_t err_ = (call);                                               \
    if (err_ != cudaSuccess) {                                               \
      std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                   cudaGetErrorString(err_));                                 \
      std::exit(EXIT_FAILURE);                                               \
    }                                                                        \
  } while (0)

// One thread = one Monte Carlo path.
__global__ void mc_kernel(float* pnl, long n, unsigned long long seed,
                          const float* l, const float* w, const float* mu,
                          const float* sigma) {
  long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  curandStatePhilox4_32_10_t st;
  curand_init(seed, (unsigned long long)idx, 0, &st);
  float z[N_ASSETS];
  float2 g0 = curand_normal2(&st);
  z[0] = g0.x;
  z[1] = g0.y;
  float2 g1 = curand_normal2(&st);
  z[2] = g1.x;
  z[3] = g1.y;
  z[4] = curand_normal(&st);
  float cz[N_ASSETS] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int r = 0; r < N_ASSETS; ++r)
    for (int c = 0; c <= r; ++c) cz[r] += l[r * N_ASSETS + c] * z[c];
  float ret = 0.0f;
  for (int a = 0; a < N_ASSETS; ++a)
    ret += w[a] * (mu[a] + sigma[a] * cz[a]);
  pnl[idx] = PORTFOLIO_VALUE * ret;
}

struct GpuStats {
  double var95 = 0, var99 = 0, cvar95 = 0, cvar99 = 0;
  double mean = 0, stddev = 0;
  double kernel_ms = 0;
};

static GpuStats run_gpu(long n, unsigned long long seed,
                        const float l[N_ASSETS][N_ASSETS]) {
  float *d_pnl = nullptr, *d_l = nullptr, *d_w = nullptr, *d_mu = nullptr,
        *d_sigma = nullptr;
  CUDA_CHECK(cudaMalloc(&d_pnl, sizeof(float) * (size_t)n));
  CUDA_CHECK(cudaMalloc(&d_l, sizeof(float) * N_ASSETS * N_ASSETS));
  CUDA_CHECK(cudaMalloc(&d_w, sizeof(float) * N_ASSETS));
  CUDA_CHECK(cudaMalloc(&d_mu, sizeof(float) * N_ASSETS));
  CUDA_CHECK(cudaMalloc(&d_sigma, sizeof(float) * N_ASSETS));
  CUDA_CHECK(cudaMemcpy(d_l, l, sizeof(float) * N_ASSETS * N_ASSETS,
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_w, kWeights, sizeof(float) * N_ASSETS,
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_mu, kMu, sizeof(float) * N_ASSETS,
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sigma, kSigma, sizeof(float) * N_ASSETS,
                        cudaMemcpyHostToDevice));

  const int threads = 256;
  const long blocks = (n + threads - 1) / threads;
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  CUDA_CHECK(cudaEventRecord(start));
  mc_kernel<<<blocks, threads>>>(d_pnl, n, seed, d_l, d_w, d_mu, d_sigma);
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventSynchronize(stop));
  float kernel_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, start, stop));

  // Sort the P&L values on the device with Thrust (ascending: worst losses
  // first), then read the VaR / CVaR percentiles off the sorted array.
  thrust::device_ptr<float> dp(d_pnl);
  thrust::sort(thrust::device, dp, dp + n);
  const long k95 = (long)(0.05 * (double)n);
  const long k99 = (long)(0.01 * (double)n);
  std::vector<float> h((size_t)n);
  CUDA_CHECK(cudaMemcpy(h.data(), d_pnl, sizeof(float) * (size_t)n,
                        cudaMemcpyDeviceToHost));
  float tail95 = thrust::reduce(thrust::device, dp, dp + k95, 0.0f,
                                thrust::plus<float>());
  float tail99 = thrust::reduce(thrust::device, dp, dp + k99, 0.0f,
                                thrust::plus<float>());

  GpuStats s;
  s.kernel_ms = kernel_ms;
  s.var95 = -(double)h[(size_t)k95];
  s.var99 = -(double)h[(size_t)k99];
  s.cvar95 = -(double)tail95 / (double)k95;
  s.cvar99 = -(double)tail99 / (double)k99;
  double sum = 0.0, sumsq = 0.0;
  for (long i = 0; i < n; ++i) {
    sum += h[(size_t)i];
    sumsq += (double)h[(size_t)i] * (double)h[(size_t)i];
  }
  s.mean = sum / (double)n;
  double var = sumsq / (double)n - s.mean * s.mean;
  s.stddev = std::sqrt(var > 0.0 ? var : 0.0);

  cudaFree(d_pnl);
  cudaFree(d_l);
  cudaFree(d_w);
  cudaFree(d_mu);
  cudaFree(d_sigma);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return s;
}
#endif  // __CUDACC__

// ---------------------------------------------------------------------------
// Statistics on a (sorted) host P&L vector.
// ---------------------------------------------------------------------------
struct Stats {
  double var95 = 0, var99 = 0, cvar95 = 0, cvar99 = 0;
  double mean = 0, stddev = 0;
};

static Stats stats_from_sorted(std::vector<float>& pnl) {
  const long n = (long)pnl.size();
  std::sort(pnl.begin(), pnl.end());
  const long k95 = (long)(0.05 * (double)n);
  const long k99 = (long)(0.01 * (double)n);
  Stats s;
  s.var95 = -(double)pnl[(size_t)k95];
  s.var99 = -(double)pnl[(size_t)k99];
  double tail95 = 0.0, tail99 = 0.0;
  for (long i = 0; i < k95; ++i) tail95 += pnl[(size_t)i];
  for (long i = 0; i < k99; ++i) tail99 += pnl[(size_t)i];
  s.cvar95 = -tail95 / (double)k95;
  s.cvar99 = -tail99 / (double)k99;
  double sum = 0.0, sumsq = 0.0;
  for (long i = 0; i < n; ++i) {
    sum += pnl[(size_t)i];
    sumsq += (double)pnl[(size_t)i] * (double)pnl[(size_t)i];
  }
  s.mean = sum / (double)n;
  double var = sumsq / (double)n - s.mean * s.mean;
  s.stddev = std::sqrt(var > 0.0 ? var : 0.0);
  return s;
}

// Sanity checks that any correct VaR computation must satisfy.
static bool sanity_ok(const Stats& s) {
  if (!(s.var95 > 0.0 && s.var99 > s.var95)) return false;
  if (!(s.cvar95 >= s.var95 && s.cvar99 >= s.var99)) return false;
  if (!(s.stddev > 0.0)) return false;
  return true;
}

static void print_stats(const char* label, const Stats& s, double ms) {
  std::printf("[%s] VaR 95%% = $%10.2f   VaR 99%% = $%10.2f\n", label, s.var95,
              s.var99);
  std::printf("[%s] CVaR 95%% = $%10.2f  CVaR 99%% = $%10.2f\n", label, s.cvar95,
              s.cvar99);
  std::printf("[%s] mean P&L = $%10.2f  stddev = $%10.2f  time = %.2f ms\n",
              label, s.mean, s.stddev, ms);
}

int main(int argc, char** argv) {
  long num_paths = 1000000;
  unsigned long long seed = 42;
  bool force_cpu = false;
  bool verify = false;
  bool paths_set = false;
  bool seed_set = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--cpu") == 0) {
      force_cpu = true;
    } else if (std::strcmp(argv[i], "--verify") == 0) {
      verify = true;
    } else if (!paths_set) {
      num_paths = std::atol(argv[i]);
      paths_set = true;
    } else if (!seed_set) {
      seed = std::strtoull(argv[i], nullptr, 10);
      seed_set = true;
    }
  }
  if (num_paths < 10000) num_paths = 10000;

  float l[N_ASSETS][N_ASSETS];
  if (!cholesky(kCorr, l)) {
    std::fprintf(stderr, "Correlation matrix is not positive definite.\n");
    return EXIT_FAILURE;
  }

  std::printf("Monte Carlo Value-at-Risk — %ld paths, seed %llu\n", num_paths,
              seed);
  std::printf("Portfolio value: $%.0f, %d assets\n", (double)PORTFOLIO_VALUE,
              N_ASSETS);
  for (int a = 0; a < N_ASSETS; ++a)
    std::printf("  %-22s weight %.2f  mu %.4f  sigma %.3f\n", kAssetNames[a],
                (double)kWeights[a], (double)kMu[a], (double)kSigma[a]);

  bool have_gpu = false;
  std::string device_name = "none";
#ifdef __CUDACC__
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0) {
    have_gpu = true;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess)
      device_name = prop.name;
  }
#endif
  std::printf("CUDA device: %s\n",
              have_gpu ? device_name.c_str() : "none detected");

  Stats cpu_stats;
  double cpu_ms = 0.0;
  bool ran_gpu = false;
  double gpu_ms = 0.0;
  Stats gpu_stats;

#ifdef __CUDACC__
  if (have_gpu && !force_cpu) {
    GpuStats g = run_gpu(num_paths, seed, l);
    gpu_stats.var95 = g.var95;
    gpu_stats.var99 = g.var99;
    gpu_stats.cvar95 = g.cvar95;
    gpu_stats.cvar99 = g.cvar99;
    gpu_stats.mean = g.mean;
    gpu_stats.stddev = g.stddev;
    gpu_ms = g.kernel_ms;
    ran_gpu = true;
    print_stats("GPU", gpu_stats, gpu_ms);
  }
#endif

  // CPU reference run: always run for the speedup comparison, and as the
  // primary result when no GPU is available.
  {
    std::vector<float> pnl;
    auto t0 = std::chrono::steady_clock::now();
    run_cpu(num_paths, seed, l, pnl);
    auto t1 = std::chrono::steady_clock::now();
    cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    cpu_stats = stats_from_sorted(pnl);
    print_stats("CPU", cpu_stats, cpu_ms);
  }

  const Stats& report = ran_gpu ? gpu_stats : cpu_stats;
  if (ran_gpu) {
    std::printf("Speedup (CPU time / GPU kernel time): %.1fx\n",
                cpu_ms / gpu_ms);
  }

  // Write results CSV.
  std::error_code ec;
  std::filesystem::create_directories("results", ec);
  FILE* csv = std::fopen("results/var_results.csv", "w");
  if (csv) {
    std::fprintf(csv,
                 "num_paths,seed,device,var95,var99,cvar95,cvar99,mean,stddev,"
                 "gpu_ms,cpu_ms,speedup\n");
    std::fprintf(csv, "%ld,%llu,%s,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,", num_paths,
                 seed, ran_gpu ? device_name.c_str() : "cpu-only",
                 report.var95, report.var99, report.cvar95, report.cvar99,
                 report.mean, report.stddev);
    if (ran_gpu)
      std::fprintf(csv, "%.2f,%.2f,%.2f\n", gpu_ms, cpu_ms,
                   cpu_ms / gpu_ms);
    else
      std::fprintf(csv, ",%.2f,\n", cpu_ms);
    std::fclose(csv);
    std::printf("Results written to results/var_results.csv\n");
  }

  if (verify) {
    bool ok = sanity_ok(report);
    if (ran_gpu) {
      // GPU and CPU use different RNG streams, so compare statistically:
      // VaR 95% / 99% must agree within 5%.
      double d95 = std::fabs(gpu_stats.var95 - cpu_stats.var95) /
                   cpu_stats.var95;
      double d99 = std::fabs(gpu_stats.var99 - cpu_stats.var99) /
                   cpu_stats.var99;
      std::printf("GPU vs CPU: VaR95 diff %.2f%%, VaR99 diff %.2f%%\n",
                  100.0 * d95, 100.0 * d99);
      ok = ok && sanity_ok(gpu_stats) && sanity_ok(cpu_stats) && d95 < 0.05 &&
           d99 < 0.05;
    }
    std::printf("VERIFICATION: %s\n", ok ? "PASS" : "FAIL");
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
