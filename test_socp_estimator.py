"""Test SOCP estimator with a non-optimal initial solution."""

import numpy as np
import cvxpy as cp
from experiments import _solve_socp, _socp_estimator, socp_data

def test_socp_with_poor_start():
    """Test SOCP estimator starting with a suboptimal column set."""

    print("="*70)
    print("Testing SOCP Estimator with Suboptimal Initial Solution")
    print("="*70)

    # Load the portfolio data
    data = socp_data()
    F = data["F"]
    G = data["G"]
    b = data["b"]
    c = data["c"]
    gamma = data["gamma"]
    n = F.shape[1]

    print(f"\nPortfolio problem: {n} assets")
    print(f"Target return: {b[1]:.6f}")
    print(f"Risk aversion: {gamma}")

    # Solve full problem for reference
    full_sol = _solve_socp(data, list(range(n)))
    print(f"\nOptimal objective (all {n} assets): {full_sol.obj:.6f}")

    # Test with different initial subsets (NOT using the optimal warm start)
    test_configs = [
        ("First 5 assets", list(range(5))),
        ("First 10 assets", list(range(10))),
        ("First 15 assets", list(range(15))),
        ("First 20 assets", list(range(20))),
        ("Optimal support", data["initial"]),
    ]

    print(f"\n{'Config':<25} {'Active':<8} {'Objective':<12} {'Estimator':<12} {'True Error':<12} {'Ratio'}")
    print("-" * 85)

    for config_name, active in test_configs:
        sol = _solve_socp(data, active)
        true_error = sol.obj - full_sol.obj

        if len(active) < n:
            eta = _socp_estimator(data, active, sol)
            ratio = eta / true_error if abs(true_error) > 1e-8 else "inf"
            print(f"{config_name:<25} {len(active):<8} {sol.obj:<12.6f} {eta:<12.6f} {true_error:<12.6f} {ratio if isinstance(ratio, str) else f'{ratio:.3f}'}")
        else:
            print(f"{config_name:<25} {len(active):<8} {sol.obj:<12.6f} {'---':<12} {true_error:<12.6f} ---")

    # Detailed analysis for first 5 assets
    print("\n" + "="*70)
    print("Detailed Analysis: First 5 Assets")
    print("="*70)

    active = list(range(5))
    sol = _solve_socp(data, active)
    true_error = sol.obj - full_sol.obj
    eta = _socp_estimator(data, active, sol)

    print(f"\nActive assets: {active}")
    print(f"Restricted objective: {sol.obj:.6f}")
    print(f"Optimal objective: {full_sol.obj:.6f}")
    print(f"True error: {true_error:.6f}")
    print(f"Estimator: {eta:.6f}")
    print(f"Ratio (estimator/true error): {eta/true_error if abs(true_error) > 1e-8 else 'inf':.3f}")

    print(f"\nRestricted solution:")
    print(f"  x = {sol.x}")
    print(f"  rho = {sol.extras['rho']:.6f}")
    print(f"  ||Gx|| = {np.linalg.norm(G[:, active] @ sol.x):.6f}")

    # Check constraint satisfaction
    residual = F[:, active] @ sol.x - b
    print(f"\nConstraint residuals:")
    print(f"  ||Fx - b|| = {np.linalg.norm(residual):.2e}")
    print(f"  Budget constraint: sum(x) = {np.sum(sol.x):.6f} (should be 1.0)")
    print(f"  Return constraint: mu^T x = {(F[1, active] @ sol.x):.6f} (target: {b[1]:.6f})")

if __name__ == "__main__":
    test_socp_with_poor_start()
