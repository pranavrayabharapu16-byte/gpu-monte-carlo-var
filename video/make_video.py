#!/usr/bin/env python3
"""Build the capstone presentation video.

Generates 8 slides (1920x1080 PNGs) with matplotlib, narrates them with
gTTS, and assembles the final video with ffmpeg. Run from the repo root:

    python3 video/make_video.py

Output: video/out/presentation.mp4
"""

import math
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from gtts import gTTS

OUT = os.path.join("video", "out")
os.makedirs(OUT, exist_ok=True)

W, H = 1920, 1080
BG = "#0b1220"
PANEL = "#12233d"
FG = "#e8eef7"
GREY = "#9fb0c3"
ACCENT = "#4da3ff"
GREEN = "#3ddc84"
AMBER = "#ffb020"
RED = "#ff5c5c"

REPO = "github.com/pranavrayabharapu16-byte/gpu-monte-carlo-var"

plt.rcParams["font.family"] = "DejaVu Sans"

NARRATION = [
    "Hello, I'm Pranav Rayabharapu. This is my capstone project for the GPU Programming Specialization, course four, CUDA Advanced Libraries. My project is a GPU-accelerated Monte Carlo Value-at-Risk simulation for a five-asset portfolio, built with CUDA, cuRAND and Thrust.",
    "Value at Risk, or VaR, answers a simple question: how much could we lose on a bad day? For a portfolio worth one million dollars, the one-day VaR at 95 percent confidence is the loss that is only exceeded on five days out of a hundred. The VaR at 99 percent is the loss exceeded on only one day in a hundred. CVaR, or expected shortfall, is the average loss in the tail beyond VaR. Banks and asset managers use VaR every day to set capital reserves and trading limits. The standard way to estimate VaR is Monte Carlo simulation: generate many possible market scenarios, compute the portfolio loss in each, and read the VaR off the tail of the distribution. The more scenarios, the more accurate the tail, and that is exactly where a GPU helps.",
    "The portfolio in this project is worth one million dollars, spread across five assets: thirty percent in US large-cap equity, twenty-five percent in international equity, twenty percent in government bonds, fifteen percent in corporate bonds, and ten percent in commodities. Each asset has an expected daily return and a daily volatility, and the assets move together according to a correlation matrix. That matrix is factorised on the host CPU with a Cholesky decomposition, which lets us turn independent random numbers into correctly correlated asset returns.",
    "Here is how the simulation runs on the GPU. One CUDA thread simulates one complete Monte Carlo path. Each thread draws five independent standard normal random numbers using cuRAND, with the Philox generator, which is designed for massively parallel use. It multiplies those numbers by the Cholesky factor, so the asset returns have the right correlations, and computes the portfolio return as the weighted sum of the asset returns. With one million threads, we get one million possible one-day outcomes in about a millisecond. The profit and loss values are then sorted on the device using Thrust, and the VaR and CVaR are read off the sorted distribution. A serial CPU implementation of the same simulation runs alongside for correctness checking and for the speedup comparison.",
    "The whole project is a single CUDA source file, plus a Makefile. You build it with make, run it with one million paths and seed 42, and the verify flag runs the CPU reference and compares the VaR numbers, printing pass if they agree within five percent. The project also includes a GitHub Actions workflow that builds the code with nvcc in a CUDA container and runs the self-check, so every commit is tested. The repository is public on GitHub.",
    "Here are the verified results, from a run on an NVIDIA Tesla T4 GPU in Google Colab, with one million paths and seed 42. The GPU reports a VaR at 95 percent of fourteen thousand seven hundred seventy-two dollars, and a VaR at 99 percent of twenty-one thousand nineteen dollars. The expected shortfall is eighteen thousand five hundred ninety-five dollars at 95 percent, and twenty-four thousand eighty-nine dollars at 99 percent. The CPU reference gives almost identical numbers. The VaR values agree to within zero point zero five and zero point one two percent, so the verification passes.",
    "The performance story is just as clear. The chart on the left shows the distribution of simulated one-day profit and loss, with the VaR thresholds marked in the left tail. The GPU kernel finishes in one point one milliseconds, while the serial CPU reference needs one hundred thirty point nine milliseconds, a speedup of about one hundred nineteen times. And the speedup costs nothing in accuracy: the GPU and CPU VaR values agree to within a fraction of a percent. The full console log and the CSV file with these numbers are committed in the results folder of the repository.",
    "To conclude: Monte Carlo Value-at-Risk is a natural fit for the GPU. One thread per scenario, cuRAND for parallel random numbers, and Thrust for the device-side sort. The project verifies its own results against a CPU reference and runs about one hundred nineteen times faster on a Tesla T4. Thank you for watching. The code, the verified results, and the build instructions are all in the GitHub repository shown on screen.",
]


def run(cmd, cwd=None):
    try:
        subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        print("FAILED:", " ".join(cmd))
        print(e.stderr[-2000:])
        sys.exit(1)


def save(fig, name):
    path = os.path.join(OUT, name + ".png")
    fig.savefig(path)
    plt.close(fig)
    print("slide:", path)


def base(title_text, page):
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), W, H, color=BG, zorder=0))
    ax.add_patch(plt.Rectangle((0, 1010), W, 70, color=PANEL, zorder=1))
    ax.add_patch(plt.Rectangle((90, 1000), 120, 8, color=ACCENT, zorder=2))
    ax.text(90, 940, title_text, color=FG, fontsize=48, fontweight="bold",
            va="center", ha="left")
    ax.text(90, 48, "Pranav Rayabharapu  \u2022  GPU Specialization Capstone",
            color=GREY, fontsize=20, va="center", ha="left")
    ax.text(1830, 48, "%d / 8" % page, color=GREY, fontsize=20,
            va="center", ha="right")
    return fig, ax


def bullets(ax, lines, y0=840, dy=72, size=30, x=110):
    for i, (txt, color) in enumerate(lines):
        ax.text(x, y0 - i * dy, "\u2022  " + txt, color=color, fontsize=size,
                va="center", ha="left")


def slide1():
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), W, H, color=BG, zorder=0))
    ax.add_patch(plt.Rectangle((0, 1010), W, 70, color=PANEL, zorder=1))
    ax.add_patch(plt.Rectangle((90, 640), 120, 8, color=ACCENT, zorder=2))
    ax.text(90, 880, "GPU-Accelerated Monte Carlo", color=FG, fontsize=72,
            fontweight="bold", va="center", ha="left")
    ax.text(90, 780, "Value-at-Risk (VaR)", color=ACCENT, fontsize=72,
            fontweight="bold", va="center", ha="left")
    ax.text(90, 560, "A five-asset portfolio risk simulation with CUDA, cuRAND and Thrust",
            color=FG, fontsize=32, va="center", ha="left")
    ax.text(90, 420, "Pranav Rayabharapu", color=FG, fontsize=36,
            fontweight="bold", va="center", ha="left")
    ax.text(90, 350, "GPU Programming Specialization \u2014 Course 4: CUDA Advanced Libraries",
            color=GREY, fontsize=28, va="center", ha="left")
    ax.text(90, 290, "GPU Specialization Capstone Project", color=GREY,
            fontsize=28, va="center", ha="left")
    ax.text(90, 150, REPO, color=ACCENT, fontsize=26, va="center", ha="left")
    ax.text(1830, 48, "1 / 8", color=GREY, fontsize=20, va="center", ha="right")
    save(fig, "slide_01")


def slide2():
    fig, ax = base("What is Value-at-Risk?", 2)
    bullets(ax, [
        ("VaR answers: how much could we lose on a bad day?", FG),
        ("VaR 95%: the loss exceeded on only 5 days out of 100", FG),
        ("VaR 99%: the loss exceeded on only 1 day out of 100", FG),
        ("CVaR (Expected Shortfall): the average loss in the tail beyond VaR", FG),
        ("Banks use VaR to set capital reserves and trading limits", FG),
        ("Monte Carlo: simulate many possible market days, read VaR off the tail", FG),
        ("More scenarios = a more accurate tail \u2014 a natural job for a GPU", ACCENT),
    ])
    save(fig, "slide_02")


def slide3():
    fig, ax = base("The portfolio: \\$1,000,000 across five assets", 3)
    rows = [
        ("Asset", "Weight", "mu", "sigma", GREY, True),
        ("US large-cap equity", "30%", "0.0004", "0.012", FG, False),
        ("International equity", "25%", "0.0003", "0.018", FG, False),
        ("Government bonds", "20%", "0.0005", "0.010", FG, False),
        ("Corporate bonds", "15%", "0.0002", "0.022", FG, False),
        ("Commodities", "10%", "0.0006", "0.015", FG, False),
    ]
    xs = [110, 900, 1180, 1480]
    y = 830
    for asset, w, mu, sig, color, bold in rows:
        weight = "bold" if bold else "normal"
        for x, val in zip(xs, [asset, w, mu, sig]):
            ax.text(x, y, val, color=color, fontsize=32, fontweight=weight,
                    va="center", ha="left")
        y -= 78
    ax.text(110, 300, "Assets move together: a correlation matrix links them.",
            color=FG, fontsize=30, va="center", ha="left")
    ax.text(110, 230, "The matrix is factorised on the host with a Cholesky decomposition (Corr = L L^T).",
            color=GREY, fontsize=28, va="center", ha="left")
    save(fig, "slide_03")


def slide4():
    fig, ax = base("Method: one thread = one Monte Carlo path", 4)
    steps = [
        ("1.", "cuRAND (Philox4x32-10): each thread draws 5 independent standard normals"),
        ("2.", "Multiply by the Cholesky factor L \u2014 correctly correlated asset returns"),
        ("3.", "Portfolio return r = sum of w_i x (mu_i + sigma_i x z_i)"),
        ("4.", "Thrust sorts 1,000,000 P&L values; VaR / CVaR read off the tail"),
        ("5.", "Serial CPU reference runs the same simulation for checking + speedup"),
    ]
    y = 830
    for num, txt in steps:
        ax.text(110, y, num, color=ACCENT, fontsize=34, fontweight="bold",
                va="center", ha="left")
        ax.text(190, y, txt, color=FG, fontsize=30, va="center", ha="left")
        y -= 92
    save(fig, "slide_04")


def slide5():
    fig, ax = base("The code: one CUDA file + a Makefile", 5)
    ax.add_patch(plt.Rectangle((90, 480), 1740, 400, color=PANEL, zorder=1))
    cmds = [
        ("\\$ make", "# build with nvcc"),
        ("\\$ ./monte_carlo_var", "# 1,000,000 paths, seed 42"),
        ("\\$ ./monte_carlo_var 200000 --verify", "# GPU vs CPU self-check"),
        ("\\$ make cpu", "# CPU-only build with g++"),
        ("\\$ ./monte_carlo_var_cpu 200000 --verify", "# CPU reference self-check"),
    ]
    y = 820
    for cmd, note in cmds:
        ax.text(130, y, cmd, color=GREEN, fontsize=28, fontfamily="monospace",
                va="center", ha="left", zorder=2)
        ax.text(1150, y, note, color=GREY, fontsize=26, va="center", ha="left", zorder=2)
        y -= 66
    bullets(ax, [
        ("Single CUDA source file: src/monte_carlo_var.cu", FG),
        ("Thrust sort + reduce compute VaR / CVaR on the device", FG),
        ("--verify compares GPU vs CPU VaR within 5% and prints PASS / FAIL", FG),
        ("GitHub Actions builds with nvcc and runs --verify on every push", FG),
    ], y0=400, dy=64, size=28)
    save(fig, "slide_05")


def slide6():
    fig, ax = base("Verified results \u2014 Tesla T4", 6)
    ax.text(110, 875, "1,000,000 paths, seed 42 \u2014 Google Colab", color=GREY,
            fontsize=26, va="center", ha="left")
    headers = ["", "VaR 95%", "VaR 99%", "CVaR 95%", "CVaR 99%", "Time"]
    xs = [110, 330, 620, 910, 1200, 1520]
    y = 800
    for x, h in zip(xs, headers):
        ax.text(x, y, h, color=GREY, fontsize=28, fontweight="bold",
                va="center", ha="left")
    data = [
        ("GPU", ["\\$14,772.26", "\\$21,019.41", "\\$18,594.50", "\\$24,089.49", "1.10 ms"], GREEN),
        ("CPU", ["\\$14,764.82", "\\$21,043.66", "\\$18,602.80", "\\$24,164.44", "130.92 ms"], FG),
    ]
    y = 720
    for label, vals, color in data:
        ax.text(110, y, label, color=color, fontsize=30, fontweight="bold",
                va="center", ha="left")
        for x, v in zip(xs[1:], vals):
            ax.text(x, y, v, color=color, fontsize=30, va="center", ha="left")
        y -= 80
    ax.add_patch(plt.Rectangle((90, 480), 1740, 120, color=PANEL, zorder=1))
    ax.text(110, 540, "GPU vs CPU agree within 0.05% / 0.12%  \u2014  VERIFICATION: PASS",
            color=GREEN, fontsize=30, fontweight="bold", va="center", ha="left", zorder=2)
    ax.text(110, 380, "Full console log: results/run_log.txt   \u2022   Numbers: results/var_results.csv",
            color=GREY, fontsize=26, va="center", ha="left")
    save(fig, "slide_06")


def slide7():
    fig, ax = base("What the numbers look like", 7)
    mu, sd = 372.51, 9202.82
    x = np.linspace(-45000, 45000, 600)
    pdf = np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
    lax = fig.add_axes([0.06, 0.22, 0.40, 0.55])
    lax.plot(x, pdf, color=ACCENT, lw=3)
    lax.fill_between(x, pdf, where=(x < -14772.26), color=AMBER, alpha=0.55)
    lax.axvline(-14772.26, color=AMBER, lw=2)
    lax.axvline(-21019.41, color=RED, lw=2)
    lax.text(-14772.26, max(pdf) * 0.92, " VaR 95%", color=AMBER, fontsize=16)
    lax.text(-21019.41, max(pdf) * 0.72, " VaR 99%", color=RED, fontsize=16)
    lax.set_xlabel("Portfolio P&L (dollars)", color=FG, fontsize=16)
    lax.set_ylabel("Density", color=FG, fontsize=16)
    lax.set_title("Simulated one-day P&L distribution", color=FG, fontsize=20)
    lax.tick_params(colors=GREY, labelsize=14)
    for s in lax.spines.values():
        s.set_color(GREY)
    lax.set_facecolor(BG)
    rax = fig.add_axes([0.56, 0.22, 0.40, 0.55])
    rax.bar(["GPU kernel", "CPU reference"], [1.10, 130.92], color=[GREEN, GREY])
    rax.set_yscale("log")
    rax.set_ylabel("Time (ms, log scale)", color=FG, fontsize=16)
    rax.set_title("118.8x speedup", color=GREEN, fontsize=20, fontweight="bold")
    for i, v in enumerate([1.10, 130.92]):
        rax.text(i, v * 1.6, "%.2f ms" % v, color=FG, fontsize=18, ha="center")
    rax.tick_params(colors=GREY, labelsize=14)
    for s in rax.spines.values():
        s.set_color(GREY)
    rax.set_facecolor(BG)
    ax.add_patch(plt.Rectangle((90, 130), 1740, 70, color=PANEL, zorder=1))
    ax.text(960, 165, "VERIFICATION: PASS  \u2022  GPU vs CPU VaR agree within 0.05% / 0.12%",
            color=GREEN, fontsize=28, fontweight="bold", va="center", ha="center", zorder=2)
    save(fig, "slide_07")


def slide8():
    fig, ax = base("Conclusion", 8)
    bullets(ax, [
        ("Monte Carlo VaR is a natural fit for the GPU: one thread per scenario", FG),
        ("cuRAND gives parallel random numbers; Thrust sorts on the device", FG),
        ("Results verified against a CPU reference \u2014 VERIFICATION: PASS", GREEN),
        ("118.8x faster than the serial CPU reference on a Tesla T4", GREEN),
        ("Thank you for watching!", FG),
    ], y0=820, dy=88, size=32)
    ax.text(110, 300, REPO, color=ACCENT, fontsize=30, va="center", ha="left")
    save(fig, "slide_08")


def narrate():
    for i, text in enumerate(NARRATION, start=1):
        mp3 = os.path.join(OUT, "narr_%02d.mp3" % i)
        if not os.path.exists(mp3):
            gTTS(text=text, lang="en").save(mp3)
        print("audio:", mp3)


def duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", path], capture_output=True, text=True)
    return float(r.stdout.strip())


def build_video():
    total = 0.0
    clips = []
    for i in range(1, 9):
        png = os.path.join(OUT, "slide_%02d.png" % i)
        mp3 = os.path.join(OUT, "narr_%02d.mp3" % i)
        clip = os.path.join(OUT, "clip_%02d.mp4" % i)
        d = duration(mp3) + 0.5
        total += d
        run(["ffmpeg", "-y", "-loop", "1", "-i", png, "-i", mp3,
             "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-b:a", "128k", "-t", "%.2f" % d,
             "-movflags", "+faststart", clip])
        clips.append(clip)
        print("clip %d: %.1fs" % (i, d))
    with open(os.path.join(OUT, "concat.txt"), "w") as f:
        for c in clips:
            f.write("file '%s'\n" % os.path.basename(c))
    final = os.path.join(OUT, "presentation.mp4")
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "concat.txt",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
         "-movflags", "+faststart", "presentation.mp4"], cwd=OUT)
    print("TOTAL slide time: %.1fs (%.1f min)" % (total, total / 60.0))
    print("final duration: %.1fs" % duration(final))
    print("final size: %.1f MB" % (os.path.getsize(final) / 1e6))


if __name__ == "__main__":
    slide1()
    slide2()
    slide3()
    slide4()
    slide5()
    slide6()
    slide7()
    slide8()
    narrate()
    build_video()
    print("DONE")
