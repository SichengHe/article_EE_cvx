"""Test improved estimators against the original."""

import numpy as np
from experiments import _solve_lp, _lp_estimator, cutting_stock_data
from improved_estimator import (_lp_estimator_improved, _lp_estimator_simple_fix,
                                 _lp_estimator_dual_based, _lp_estimator_second_order,
                                 _lp_estimator_adaptive)

def compare_estimators():
    """Compare all estimator variants on cutting stock problem."""

    print("="*70)
    print("Comparing Estimator Variants on Cutting Stock Problem")
    print("="*70)

    data = cutting_stock_data()
    A = data["A"]
    b = data["b"]
    c = data["c"]
    order = data["order"]

    # Solve full problem for reference
    full_sol = _solve_lp(A, b, c, order)
    print(f"\nOptimal objective: {full_sol.obj:.4f}")

    # Test at different column set sizes
    test_sizes = [len(data["initial"]), 5, 7, 10, 15, len(order)]

    print(f"\n{'Active':<8} {'Obj':<10} {'True Err':<10} {'Orig':<10} {'2nd-ord':<10} {'Adapt':<10} {'Dual':<10}")
    print("-" * 75)

    for n_cols in test_sizes:
        if n_cols > len(order):
            continue

        active = order[:n_cols]
        sol = _solve_lp(A, b, c, active)
        true_error = sol.obj - full_sol.obj

        if n_cols < len(order):
            eta_orig = _lp_estimator(A, b, c, active, sol)
            eta_second = _lp_estimator_second_order(A, b, c, active, sol)
            eta_adaptive = _lp_estimator_adaptive(A, b, c, active, sol)
            eta_dual = _lp_estimator_dual_based(A, b, c, active, sol)

            print(f"{n_cols:<8} {sol.obj:<10.4f} {true_error:<10.4f} "
                  f"{eta_orig:<10.4f} {eta_second:<10.4f} "
                  f"{eta_adaptive:<10.4f} {eta_dual:<10.4f}")
        else:
            print(f"{n_cols:<8} {sol.obj:<10.4f} {true_error:<10.4f} "
                  f"{'---':<10} {'---':<10} {'---':<10} {'---':<10}")

    # Detailed comparison at initial size
    print("\n" + "="*70)
    print("Detailed Analysis at Initial Configuration")
    print("="*70)

    active = data["initial"]
    sol = _solve_lp(A, b, c, active)
    true_error = sol.obj - full_sol.obj

    eta_orig = _lp_estimator(A, b, c, active, sol)
    eta_second = _lp_estimator_second_order(A, b, c, active, sol)
    eta_adaptive = _lp_estimator_adaptive(A, b, c, active, sol)
    eta_dual = _lp_estimator_dual_based(A, b, c, active, sol)

    print(f"\nActive columns: {len(active)}")
    print(f"Restricted objective: {sol.obj:.4f}")
    print(f"Optimal objective: {full_sol.obj:.4f}")
    print(f"True error: {true_error:.4f}")
    print()
    print(f"{'Estimator':<25} {'Value':<12} {'Ratio':<12} {'Assessment'}")
    print("-" * 70)
    print(f"{'Original (1st-order)':<25} {eta_orig:<12.4f} {eta_orig/true_error:<12.3f} "
          f"{'Severe underestimate' if eta_orig/true_error < 0.5 else 'Good'}")
    print(f"{'Second-order':<25} {eta_second:<12.4f} {eta_second/true_error:<12.3f} "
          f"{'Underestimate' if eta_second/true_error < 0.8 else 'Good' if eta_second/true_error < 1.5 else 'Overestimate'}")
    print(f"{'Adaptive (hybrid)':<25} {eta_adaptive:<12.4f} {eta_adaptive/true_error:<12.3f} "
          f"{'Underestimate' if eta_adaptive/true_error < 0.8 else 'Good' if eta_adaptive/true_error < 1.5 else 'Overestimate'}")
    print(f"{'Dual gap (upper bound)':<25} {eta_dual:<12.4f} {eta_dual/true_error:<12.3f} "
          f"{'Good' if 0.8 <= eta_dual/true_error <= 1.5 else 'Loose bound' if eta_dual/true_error > 1.5 else 'Invalid'}")

def test_simple_example():
    """Test on the simple 3-column example."""

    print("\n" + "="*70)
    print("Simple 3-Column Example")
    print("="*70)

    A = np.array([[1.0, 1.0, 1.0]])
    b = np.array([10.0])
    c = np.array([1.0, 2.0, 3.0])

    active = [1, 2]
    sol_H = _solve_lp(A, b, c, active)
    sol_full = _solve_lp(A, b, c, [0, 1, 2])

    true_error = sol_H.obj - sol_full.obj

    eta_orig = _lp_estimator(A, b, c, active, sol_H)
    eta_second = _lp_estimator_second_order(A, b, c, active, sol_H)
    eta_adaptive = _lp_estimator_adaptive(A, b, c, active, sol_H)
    eta_dual = _lp_estimator_dual_based(A, b, c, active, sol_H)

    print(f"\nTrue error: {true_error:.4f}")
    print(f"Original (1st):  {eta_orig:.4f} (ratio: {eta_orig/true_error:.3f})")
    print(f"Second-order:    {eta_second:.4f} (ratio: {eta_second/true_error:.3f})")
    print(f"Adaptive:        {eta_adaptive:.4f} (ratio: {eta_adaptive/true_error:.3f})")
    print(f"Dual gap:        {eta_dual:.4f} (ratio: {eta_dual/true_error:.3f})")

if __name__ == "__main__":
    test_simple_example()
    compare_estimators()
