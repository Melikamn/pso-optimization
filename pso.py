"""PSO (Particle Swarm Optimization) and benchmark functions."""
import numpy as np


def rosenbrock(x):
    """x: (n_particles, dim) -> (n_particles,)"""
    return np.sum(100.0 * (x[:, 1:] - x[:, :-1] ** 2) ** 2 + (1.0 - x[:, :-1]) ** 2, axis=1)


def rastrigin(x):
    d = x.shape[1]
    return 10.0 * d + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x), axis=1)


# Search range and the true optimum of each function
FUNCTIONS = {
    "Rosenbrock": {"func": rosenbrock, "lower": -5.0, "upper": 10.0, "opt_x": 1.0, "opt_f": 0.0},
    "Rastrigin": {"func": rastrigin, "lower": -5.12, "upper": 5.12, "opt_x": 0.0, "opt_f": 0.0},
}


def pso(func, dim, lower, upper, n_particles=40, n_iter=500,
        w=0.7, c1=1.5, c2=1.5, seed=None):
    """Standard global-best PSO with inertia weight.

    Returns: best position, best value, history of best value per iteration.
    """
    rng = np.random.default_rng(seed)
    v_max = 0.2 * (upper - lower)

    x = rng.uniform(lower, upper, (n_particles, dim))
    v = rng.uniform(-v_max, v_max, (n_particles, dim))

    pbest = x.copy()
    pbest_val = func(x)
    g_idx = np.argmin(pbest_val)
    gbest = pbest[g_idx].copy()
    gbest_val = pbest_val[g_idx]

    history = np.empty(n_iter)
    for t in range(n_iter):
        r1 = rng.random((n_particles, dim))
        r2 = rng.random((n_particles, dim))
        v = w * v + c1 * r1 * (pbest - x) + c2 * r2 * (gbest - x)
        v = np.clip(v, -v_max, v_max)
        x = np.clip(x + v, lower, upper)

        val = func(x)
        improved = val < pbest_val
        pbest[improved] = x[improved]
        pbest_val[improved] = val[improved]

        g_idx = np.argmin(pbest_val)
        if pbest_val[g_idx] < gbest_val:
            gbest_val = pbest_val[g_idx]
            gbest = pbest[g_idx].copy()
        history[t] = gbest_val

    return gbest, gbest_val, history
