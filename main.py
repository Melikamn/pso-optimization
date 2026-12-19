"""Runs PSO on Rosenbrock and Rastrigin, does sensitivity analysis,
and saves all results (CSV + PNG + TXT) into the results/ folder."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pso import FUNCTIONS, pso

OUT = "results"
os.makedirs(OUT, exist_ok=True)

DIM = 10
N_RUNS_BASE = 30   # independent runs for the baseline
N_RUNS_SENS = 20   # independent runs per setting in sensitivity analysis

BASE = {"n_particles": 40, "n_iter": 500, "w": 0.7, "c1": 1.5, "c2": 1.5}

# Values tried for each free parameter (one at a time, others stay at BASE)
GRID = {
    "n_particles": [10, 20, 40, 80, 160],
    "n_iter": [100, 200, 500, 1000],
    "w": [0.3, 0.5, 0.7, 0.9],
    "c1": [0.5, 1.0, 1.5, 2.0, 2.5],
    "c2": [0.5, 1.0, 1.5, 2.0, 2.5],
}


def run_many(name, n_runs, **params):
    cfg = FUNCTIONS[name]
    results = []
    for seed in range(n_runs):
        pos, val, hist = pso(cfg["func"], DIM, cfg["lower"], cfg["upper"], seed=seed, **params)
        results.append((pos, val, hist))
    return results


# ---------------------------------------------------------------- 1. free parameters table
pd.DataFrame(
    [
        ["n_particles (population)", BASE["n_particles"], "Number of particles"],
        ["n_iter (iterations)", BASE["n_iter"], "Number of iterations"],
        ["w (inertia)", BASE["w"], "Weight of previous velocity"],
        ["c1 (cognitive)", BASE["c1"], "Pull toward particle's own best"],
        ["c2 (social)", BASE["c2"], "Pull toward swarm's best"],
        ["dim", DIM, "Problem dimension"],
        ["runs", N_RUNS_BASE, "Independent runs (seeds 0..N-1)"],
    ],
    columns=["parameter", "value", "description"],
).to_csv(f"{OUT}/free_parameters.csv", index=False)

# ---------------------------------------------------------------- 2. baseline run
rows, report = [], []
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, name in zip(axes, FUNCTIONS):
    cfg = FUNCTIONS[name]
    res = run_many(name, N_RUNS_BASE, **BASE)
    vals = np.array([r[1] for r in res])
    hists = np.array([r[2] for r in res])
    best = res[int(np.argmin(vals))]
    pos_err = np.linalg.norm(best[0] - cfg["opt_x"])

    rows.append({
        "function": name,
        "best_value": vals.min(), "mean_value": vals.mean(),
        "std_value": vals.std(), "worst_value": vals.max(),
        "true_optimum_value": cfg["opt_f"],
        "abs_error_best": abs(vals.min() - cfg["opt_f"]),
        "position_error_best": pos_err,
        "n_particles": BASE["n_particles"], "n_iter": BASE["n_iter"],
    })
    report.append(
        f"{name} ({DIM}D)\n"
        f"  Optimum found: f = {vals.min():.6e} (true optimum {cfg['opt_f']})\n"
        f"  Position: {np.round(best[0], 4).tolist()}\n"
        f"  Settings: population = {BASE['n_particles']}, iterations = {BASE['n_iter']}, "
        f"w = {BASE['w']}, c1 = {BASE['c1']}, c2 = {BASE['c2']}\n"
        f"  Over {N_RUNS_BASE} runs: mean = {vals.mean():.4e}, std = {vals.std():.4e}\n"
    )

    m, s = hists.mean(0), hists.std(0)
    it = np.arange(1, BASE["n_iter"] + 1)
    ax.plot(it, m, label="mean")
    ax.fill_between(it, np.maximum(m - s, 1e-300), m + s, alpha=0.25, label="±1 std")
    ax.set_yscale("log"); ax.set_title(f"{name} convergence")
    ax.set_xlabel("iteration"); ax.set_ylabel("best f"); ax.legend()
plt.tight_layout(); plt.savefig(f"{OUT}/convergence.png", dpi=150); plt.close()

pd.DataFrame(rows).to_csv(f"{OUT}/baseline_results.csv", index=False)
with open(f"{OUT}/optimum_report.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(report))

# ---------------------------------------------------------------- 3. sensitivity analysis
sens_rows = []
for name in FUNCTIONS:
    for param, values in GRID.items():
        for v in values:
            params = {**BASE, param: v}
            vals = np.array([r[1] for r in run_many(name, N_RUNS_SENS, **params)])
            sens_rows.append({"function": name, "parameter": param, "value": v,
                              "mean": vals.mean(), "std": vals.std(), "best": vals.min()})
sens = pd.DataFrame(sens_rows)
sens.to_csv(f"{OUT}/sensitivity.csv", index=False)

# one figure per parameter (both functions)
for param in GRID:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name in zip(axes, FUNCTIONS):
        d = sens[(sens.function == name) & (sens.parameter == param)]
        ax.errorbar(d.value, d["mean"], yerr=d["std"], marker="o", capsize=4)
        ax.set_yscale("log"); ax.set_title(f"{name}: sensitivity to {param}")
        ax.set_xlabel(param); ax.set_ylabel("final f (mean ± std)")
    plt.tight_layout(); plt.savefig(f"{OUT}/sensitivity_{param}.png", dpi=150); plt.close()

# sensitivity summary: how much the mean result changes across the tested range
summary = []
for (name, param), d in sens.groupby(["function", "parameter"]):
    lo, hi = d["mean"].min(), d["mean"].max()
    summary.append({"function": name, "parameter": param,
                    "best_mean": lo, "worst_mean": hi,
                    "ratio_worst_to_best": hi / max(lo, 1e-300),
                    "best_value_of_param": d.loc[d["mean"].idxmin(), "value"]})
summary = pd.DataFrame(summary).sort_values(["function", "ratio_worst_to_best"], ascending=[True, False])
summary.to_csv(f"{OUT}/sensitivity_summary.csv", index=False)

print("\n".join(report))
print(summary.to_string(index=False))
print(f"\nAll outputs saved in ./{OUT}/")
