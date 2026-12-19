# PSO on Rosenbrock and Rastrigin

Particle Swarm Optimization (Chapter 4, metaheuristic algorithms) applied to two
benchmark functions (10 dimensions), with sensitivity analysis of the free parameters.

## Files
- `pso.py` – PSO implementation and the two benchmark functions
- `main.py` – baseline run, sensitivity analysis, saving of all outputs
- `results/` – generated outputs (CSV, PNG, TXT)

## Run
```bash
pip install -r requirements.txt
python main.py        # about 30 seconds
```

## Setup
| Function | Range | True optimum |
|---|---|---|
| Rosenbrock | [-5, 10] | f(1,…,1) = 0 |
| Rastrigin | [-5.12, 5.12] | f(0,…,0) = 0 |

Free parameters (baseline): population 40, iterations 500, w = 0.7, c1 = 1.5, c2 = 1.5.
Velocity is clamped to 20% of the search range; positions are clipped to the bounds.

## Outputs (`results/`)
- `free_parameters.csv` – free parameters and their values
- `baseline_results.csv`, `optimum_report.txt` – optimum found, accuracy (error vs. true optimum), population and iterations used
- `convergence.png` – mean ± std convergence curves over 30 independent runs
- `sensitivity.csv`, `sensitivity_<param>.png` – one-at-a-time sensitivity (20 runs per setting)
- `sensitivity_summary.csv` – ranking of parameters by how much they change the result
