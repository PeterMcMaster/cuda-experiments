"""
q4.py
Runs q1 (CPU), q2 (GPU explicit memory), and q3 (GPU unified memory)
for K = 1, 5, 10, 50, 100 million elements, parses their timing output,
and produces two log-scale plots:
  - q4_q2.png : q2 (explicit memory) — all 3 GPU scenarios + CPU baseline
  - q4_q3.png : q3 (unified memory)  — all 3 GPU scenarios + CPU baseline

Usage (run from the CUDA1 directory where the executables live):
  python3 q4.py
"""

import subprocess
import re
import sys
import os
import matplotlib
matplotlib.use('Agg')          # no display needed — saves to PNG
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

K_VALUES   = [1, 5, 10, 50, 100]
PROG_DIR   = os.path.dirname(os.path.abspath(__file__))   # same dir as this script
TIMEOUT    = 600   # seconds per run (scenario 1 at K=100 can be slow)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def run(prog, k):
    """Run ./prog k from PROG_DIR and return stdout as a string."""
    exe = os.path.join(PROG_DIR, prog)
    print(f"  running: {exe} {k}  ... ", end="", flush=True)
    try:
        r = subprocess.run([exe, str(k)], capture_output=True,
                           text=True, timeout=TIMEOUT)
        print("done")
        if r.returncode != 0:
            print(f"    WARNING: {prog} {k} exited with code {r.returncode}")
            print(r.stderr[:400])
        return r.stdout
    except subprocess.TimeoutExpired:
        print("TIMEOUT")
        return ""
    except FileNotFoundError:
        print(f"NOT FOUND — build {prog} first")
        sys.exit(1)


def parse_q1(output):
    """Return time in ms from q1 output (q1 prints seconds)."""
    m = re.search(r'Time:\s+([\d.eE+\-]+)\s+sec', output)
    return float(m.group(1)) * 1000.0 if m else float('nan')


def parse_q2_or_q3(output):
    """Return list of 3 times [t_s1, t_s2, t_s3] in ms from q2/q3 output."""
    times = re.findall(r'Time:\s+([\d.eE+\-]+)\s+ms', output)
    if len(times) == 3:
        return [float(t) for t in times]
    return [float('nan')] * 3

# ---------------------------------------------------------------------------
# Collect data
# ---------------------------------------------------------------------------

cpu_ms   = []          # q1 times
q2_ms    = [[], [], []]  # q2 scenario 1/2/3
q3_ms    = [[], [], []]  # q3 scenario 1/2/3

print("=== Collecting CPU times (q1) ===")
for k in K_VALUES:
    out = run("q1", k)
    cpu_ms.append(parse_q1(out))

print("\n=== Collecting GPU explicit-memory times (q2) ===")
for k in K_VALUES:
    out = run("q2", k)
    ts = parse_q2_or_q3(out)
    for s in range(3):
        q2_ms[s].append(ts[s])

print("\n=== Collecting GPU unified-memory times (q3) ===")
for k in K_VALUES:
    out = run("q3", k)
    ts = parse_q2_or_q3(out)
    for s in range(3):
        q3_ms[s].append(ts[s])

# ---------------------------------------------------------------------------
# Plot helper
# ---------------------------------------------------------------------------

COLORS  = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
MARKERS = ['o', 's', '^', 'D']

def make_plot(filename, title, gpu_ms):
    fig, ax = plt.subplots(figsize=(8, 5))

    labels   = ['CPU (q1)',
                 'GPU Scenario 1 (1 block, 1 thread)',
                 'GPU Scenario 2 (1 block, 256 threads)',
                 'GPU Scenario 3 (N/256 blocks, 256 threads)']
    datasets = [cpu_ms] + gpu_ms

    for data, label, color, marker in zip(datasets, labels, COLORS, MARKERS):
        ax.plot(K_VALUES, data, marker=marker, color=color,
                label=label, linewidth=2, markersize=7)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('K (millions of elements)', fontsize=12)
    ax.set_ylabel('Execution time (ms)', fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.set_xticks(K_VALUES)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.legend(fontsize=9)
    ax.grid(True, which='both', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(PROG_DIR, filename), dpi=150)
    print(f"Saved {filename}")
    plt.close()

# ---------------------------------------------------------------------------
# Generate plots
# ---------------------------------------------------------------------------

import matplotlib.ticker

make_plot('q4_q2.png',
          'GPU Explicit Memory (q2) vs CPU — Execution Time',
          q2_ms)

make_plot('q4_q3.png',
          'GPU Unified Memory (q3) vs CPU — Execution Time',
          q3_ms)

# ---------------------------------------------------------------------------
# Print summary table
# ---------------------------------------------------------------------------

print("\n=== Summary (times in ms) ===")
header = f"{'K':>6}  {'CPU':>10}  {'q2-S1':>10}  {'q2-S2':>10}  {'q2-S3':>10}"   \
         f"  {'q3-S1':>10}  {'q3-S2':>10}  {'q3-S3':>10}"
print(header)
print('-' * len(header))
for idx, k in enumerate(K_VALUES):
    print(f"{k:>6}  {cpu_ms[idx]:>10.3f}"
          f"  {q2_ms[0][idx]:>10.3f}  {q2_ms[1][idx]:>10.3f}  {q2_ms[2][idx]:>10.3f}"
          f"  {q3_ms[0][idx]:>10.3f}  {q3_ms[1][idx]:>10.3f}  {q3_ms[2][idx]:>10.3f}")
