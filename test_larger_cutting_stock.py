"""Test estimator on a larger cutting stock problem."""

import numpy as np
from experiments import _run_case, _solve_lp, _lp_estimator

def larger_cutting_stock_data():
    """Generate a slightly larger cutting stock instance."""
    stock = 100
    # Order lengths and demands
    orders = [15, 20, 25, 30, 35]
    demands = [50, 40, 30, 25, 20]

    # Generate all feasible patterns
    patterns = []

    def generate_patterns(current, remaining_length, order_idx):
        if order_idx >= len(orders):
            if any(x > 0 for x in current):
                patterns.append(tuple(current))
            return

        order_len = orders[order_idx]
        max_qty = remaining_length // order_len

        for qty in range(max_qty + 1):
            new_current = current + [qty]
            new_remaining = remaining_length - qty * order_len
            generate_patterns(new_current, new_remaining, order_idx + 1)

    generate_patterns([], stock, 0)
    patterns = sorted(set(patterns))

    print(f"Generated {len(patterns)} feasible cutting patterns")
    print(f"Orders: lengths={orders}, demands={demands}")
    print(f"Stock length: {stock}")

    A = np.array(patterns).T  # Each column is a pattern
    c = np.ones(A.shape[1])  # Unit cost per pattern
    b = np.array(demands, dtype=float)

    # Initial columns: identity patterns (one item type per pattern)
    initial = []
    for i, order_len in enumerate(orders):
        # Find pattern with only order type i
        for j, p in enumerate(patterns):
            if p[i] > 0 and all(p[k] == 0 for k in range(len(orders)) if k != i):
                initial.append(j)
                break

    order = initial + [i for i in range(len(patterns)) if i not in initial]

    print(f"Initial {len(initial)} identity patterns: indices {initial}")

    return {
        "A": A,
        "b": b,
        "c": c,
        "order": order,
        "initial": initial,
        "patterns": patterns,
        "orders": orders,
        "demands": demands,
    }

if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)

    print("="*60)
    print("Larger Cutting Stock Problem")
    print("="*60)

    data_gen = larger_cutting_stock_data
    run_lp = lambda data, active: _solve_lp(data["A"], data["b"], data["c"], active)

    _run_case(
        "Larger Cutting Stock",
        data_gen,
        run_lp,
        estimator=lambda d, a, s: _lp_estimator(d["A"], d["b"], d["c"], a, s)
    )

    # Now let's also check the estimator quality more carefully
    print("\n" + "="*60)
    print("Estimator Quality Analysis")
    print("="*60)

    data = data_gen()
    full_sol = run_lp(data, data["order"])
    print(f"\nOptimal solution value: {full_sol.obj:.4f}")

    # Test estimator at different stages
    print("\nEstimator accuracy at different column set sizes:")
    print(f"{'Active':<10} {'Objective':<12} {'True Error':<12} {'Estimator':<12} {'Ratio':<8}")
    print("-" * 60)

    for n_cols in [len(data["initial"]), 10, 20, 40, 80, len(data["order"])]:
        if n_cols > len(data["order"]):
            continue

        active = data["order"][:n_cols]
        sol = run_lp(data, active)
        true_error = sol.obj - full_sol.obj

        if n_cols < len(data["order"]):
            eta = _lp_estimator(data["A"], data["b"], data["c"], active, sol)
            ratio = eta / true_error if abs(true_error) > 1e-6 else np.nan
            print(f"{n_cols:<10} {sol.obj:<12.4f} {true_error:<12.4f} {eta:<12.4f} {ratio:<8.3f}")
        else:
            print(f"{n_cols:<10} {sol.obj:<12.4f} {true_error:<12.4f} {'---':<12} {'---':<8}")
