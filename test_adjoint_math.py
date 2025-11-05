"""Verify the adjoint calculation is correct by comparing with finite differences."""

import numpy as np
from experiments import _solve_lp, _lp_estimator

def test_adjoint_correctness():
    """Test if adjoint gives correct sensitivity.

    The adjoint λ should satisfy: dJ/dθ ≈ λ^T dR/dθ
    where θ is any parameter (e.g., right-hand side b).
    """
    # Simple LP - single constraint for simplicity
    A = np.array([[1.0, 1.0, 1.0]])
    b = np.array([10.0])
    c = np.array([1.0, 2.0, 3.0])

    print("="*60)
    print("Testing Adjoint Correctness")
    print("="*60)
    print(f"A = \n{A}")
    print(f"b = {b}")
    print(f"c = {c}")

    # Solve restricted problem
    active = [1, 2]
    sol = _solve_lp(A, b, c, active)
    print(f"\nRestricted solution (columns {active}):")
    print(f"  x_H = {sol.x}")
    print(f"  obj = {sol.obj:.6f}")
    print(f"  pi_H = {sol.duals['pi']}")

    # Get estimator
    eta = _lp_estimator(A, b, c, active, sol)
    print(f"\nEstimator: η = {eta:.6f}")

    # Now test if the adjoint is correct by perturbing b
    # and checking if the linear approximation works
    print("\n" + "="*60)
    print("Testing Adjoint Sensitivity")
    print("="*60)

    epsilon = 1e-6
    for i in range(len(b)):
        b_pert = b.copy()
        b_pert[i] += epsilon

        sol_pert = _solve_lp(A, b_pert, c, active)

        # Actual change in objective
        dobj_actual = (sol_pert.obj - sol.obj) / epsilon

        # Predicted change from adjoint (should be -pi[i])
        dobj_adjoint = -sol.duals['pi'][i]

        print(f"Perturb b[{i}]:")
        print(f"  Actual dJ/db = {dobj_actual:.6f}")
        print(f"  Adjoint = -π[{i}] = {dobj_adjoint:.6f}")
        print(f"  Match: {np.abs(dobj_actual - dobj_adjoint) < 1e-3}")

def test_error_estimate_directly():
    """Test error estimate by directly comparing with column addition."""

    print("\n" + "="*60)
    print("Direct Error Estimate Test")
    print("="*60)

    A = np.array([[1.0, 1.0, 1.0]])
    b = np.array([10.0])
    c = np.array([1.0, 2.0, 3.0])

    # Restricted: columns 1,2
    active = [1, 2]
    sol_H = _solve_lp(A, b, c, active)

    # Full: all columns
    sol_full = _solve_lp(A, b, c, [0, 1, 2])

    true_error = sol_H.obj - sol_full.obj
    eta = _lp_estimator(A, b, c, active, sol_H)

    print(f"\nRestricted obj (cols {active}): {sol_H.obj:.6f}")
    print(f"Full obj (all cols): {sol_full.obj:.6f}")
    print(f"True error: {true_error:.6f}")
    print(f"Estimator: {eta:.6f}")
    print(f"Ratio: {eta/true_error if abs(true_error) > 1e-10 else 'N/A'}")

    # Now add column 0 and see actual improvement
    active_plus = [0, 1, 2]
    sol_plus = _solve_lp(A, b, c, active_plus)
    actual_improvement = sol_H.obj - sol_plus.obj

    print(f"\nAdding column 0:")
    print(f"  New obj: {sol_plus.obj:.6f}")
    print(f"  Actual improvement: {actual_improvement:.6f}")
    print(f"  Predicted improvement (η): {eta:.6f}")
    print(f"  Ratio: {eta/actual_improvement if abs(actual_improvement) > 1e-10 else 'N/A'}")

    # Check reduced cost of missing column
    rc_0 = c[0] - A[:, 0].T @ sol_H.duals['pi']
    rc_0_val = rc_0 if np.isscalar(rc_0) else rc_0[0]
    print(f"\nReduced cost of column 0: {rc_0_val:.6f}")
    print(f"  Positive RC means column looks unprofitable from restricted dual")
    print(f"  But it actually improves objective by {actual_improvement:.6f}")

def test_linearization():
    """Test if the linearization R(z*) ≈ R(z_H) + R'(z_H)(z* - z_H) is valid."""

    print("\n" + "="*60)
    print("Testing KKT Residual Linearization")
    print("="*60)

    A = np.array([[1.0, 1.0, 1.0]])
    b = np.array([10.0])
    c = np.array([1.0, 2.0, 3.0])

    active = [1, 2]
    sol_H = _solve_lp(A, b, c, active)
    sol_full = _solve_lp(A, b, c, [0, 1, 2])

    # Prolonged restricted solution
    x_H_full = np.zeros(3)
    x_H_full[active] = sol_H.x
    pi_H = sol_H.duals['pi']
    s_H_full = np.zeros(3)

    # Full optimal solution
    x_star = sol_full.x
    pi_star = sol_full.duals['pi']
    s_star = np.maximum(0, c - A.T @ pi_star)

    # Residual at prolonged solution
    r_H = np.concatenate([
        A @ x_H_full - b,
        A.T @ pi_H + s_H_full - c,
        x_H_full * s_H_full
    ])

    # Residual at optimal (should be ~0)
    r_star = np.concatenate([
        A @ x_star - b,
        A.T @ pi_star + s_star - c,
        x_star * s_star
    ])

    print(f"\nRestricted solution prolonged:")
    print(f"  x = {x_H_full}")
    print(f"  π = {pi_H}")
    print(f"  Residual norm: {np.linalg.norm(r_H):.6f}")

    print(f"\nOptimal solution:")
    print(f"  x = {x_star}")
    print(f"  π = {pi_star}")
    print(f"  Residual norm: {np.linalg.norm(r_star):.6f}")

    print(f"\nState difference:")
    print(f"  Δx = {x_star - x_H_full}")
    print(f"  Δπ = {pi_star - pi_H}")

    # The error estimate is η = -λ^T r_H
    # This assumes J(z*) - J(z_H) ≈ λ^T R'(z_H) (z* - z_H) = -λ^T r_H
    # This linearization might not be valid if z* is far from z_H!

    obj_diff = sol_H.obj - sol_full.obj
    print(f"\nObjective difference: {obj_diff:.6f}")
    print(f"Ratio of ||Δz|| to ||z||: {np.linalg.norm(x_star - x_H_full) / np.linalg.norm(x_H_full):.3f}")

if __name__ == "__main__":
    test_adjoint_correctness()
    test_error_estimate_directly()
    test_linearization()
