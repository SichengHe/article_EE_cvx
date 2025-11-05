"""Improved LP estimator with better prolongation.

Instead of just setting inactive columns to zero, we use the restricted dual
to estimate what the inactive primal variables "should" be, inspired by
Darmofal-Fidkowski's adaptive mesh refinement in CFD.

Key idea: For inactive columns, estimate x_j from the reduced cost and
complementarity. If the reduced cost is "negative enough", the column should
be active in the true solution.
"""

import numpy as np
from typing import List
from experiments import MasterSolution

def _lp_estimator_improved(A: np.ndarray, b: np.ndarray, c: np.ndarray,
                           active: List[int], sol: MasterSolution) -> float:
    """Improved adjoint-weighted residual estimator with better prolongation."""

    A_H = A[:, active]
    c_H = c[active]
    x_H = sol.x
    pi_H = sol.duals["pi"]

    n_cols = A.shape[1]
    n_rows = A.shape[0]
    n_active = len(active)

    # Step 1: Better prolongation using reduced cost information
    # For inactive columns, estimate their value based on reduced cost
    full_x = np.zeros(n_cols)
    full_x[active] = x_H

    # Compute reduced costs for ALL columns
    reduced_costs = c - A.T @ pi_H

    # For inactive columns with negative reduced cost, estimate their contribution
    # Heuristic: if rc < 0, column wants to enter basis
    # Estimate x_j proportional to -rc (more negative = more should be in solution)
    inactive_mask = np.ones(n_cols, dtype=bool)
    inactive_mask[active] = False

    for j in np.where(inactive_mask)[0]:
        rc_j = reduced_costs[j]
        if rc_j < 0:
            # Estimate how much this column would be used
            # Simple heuristic: scale by magnitude of reduced cost
            # and constraint compatibility
            full_x[j] = max(0, -rc_j * 0.1)  # Scale factor to tune

    # Adjust to maintain feasibility Ax = b approximately
    residual = A @ full_x - b
    correction = np.linalg.lstsq(A[:, active], -residual, rcond=None)[0]
    full_x[active] += correction
    full_x = np.maximum(0, full_x)  # Ensure non-negativity

    # Step 2: Build restricted Jacobian (same as before)
    reg = np.mean(x_H)
    s_H = np.full(n_active, reg)
    X_H_diag = np.diag(x_H)
    S_H_diag = np.diag(s_H)

    R_H_top = np.hstack([A_H, np.zeros((n_rows, n_rows)), np.zeros((n_rows, n_active))])
    R_H_mid = np.hstack([np.zeros((n_active, n_active)), A_H.T, np.eye(n_active)])
    R_H_bot = np.hstack([S_H_diag, np.zeros((n_active, n_rows)), X_H_diag])
    R_H_prime = np.vstack([R_H_top, R_H_mid, R_H_bot])

    # Step 3: Solve adjoint on restricted system
    J_grad_H = np.concatenate([c_H, np.zeros(n_rows), np.zeros(n_active)])
    lambda_H = np.linalg.solve(R_H_prime.T, J_grad_H)

    # Step 4: Prolong adjoint (enhanced)
    lambda_x_H = lambda_H[:n_active]
    lambda_pi = lambda_H[n_active:n_active+n_rows]
    lambda_s_H = lambda_H[n_active+n_rows:]

    lambda_x = np.zeros(n_cols)
    lambda_x[active] = lambda_x_H

    # For inactive columns, use a smoother prolongation of lambda_s
    # based on reduced cost similarity
    lambda_s = np.zeros(n_cols)
    lambda_s[active] = lambda_s_H

    # Extrapolate lambda_s to inactive columns based on reduced cost pattern
    if len(lambda_s_H) > 0:
        avg_lambda_s = np.mean(np.abs(lambda_s_H))
        for j in np.where(inactive_mask)[0]:
            rc_j = reduced_costs[j]
            # Columns with similar reduced cost get similar adjoint values
            lambda_s[j] = avg_lambda_s * (1.0 + 0.1 * rc_j)

    # Step 5: Compute residual with improved prolongation
    s_full = np.zeros(n_cols)

    r1 = A @ full_x - b
    r2 = A.T @ pi_H + s_full - c
    r3 = full_x * s_full

    # Compute eta
    eta = -(lambda_pi @ r1 + lambda_s @ r2 + lambda_x @ r3)

    return float(eta)


def _lp_estimator_simple_fix(A: np.ndarray, b: np.ndarray, c: np.ndarray,
                              active: List[int], sol: MasterSolution) -> float:
    """Simpler fix: just use reduced cost-weighted residual directly.

    Instead of the full adjoint machinery, approximate the error by
    weighing the dual feasibility residual by the reduced costs.
    """

    pi_H = sol.duals["pi"]

    # Compute reduced costs
    reduced_costs = c - A.T @ pi_H

    # Error estimate: sum of negative reduced costs weighted by potential contribution
    # This is inspired by column generation pricing: we want columns with negative RC
    eta = 0.0

    inactive_mask = np.ones(A.shape[1], dtype=bool)
    inactive_mask[active] = False

    for j in np.where(inactive_mask)[0]:
        rc_j = reduced_costs[j]
        if rc_j < 0:
            # This column has negative reduced cost, so it could improve objective
            # Estimate its potential contribution
            # Use ||A[:, j]|| as a measure of its "importance"
            col_norm = np.linalg.norm(A[:, j])
            eta += -rc_j * col_norm

    return float(eta)


def _lp_estimator_dual_based(A: np.ndarray, b: np.ndarray, c: np.ndarray,
                              active: List[int], sol: MasterSolution) -> float:
    """Dual-based error estimate using restricted dual feasibility gap.

    The restricted dual may be infeasible for the full problem.
    Estimate error from the dual infeasibility.
    """

    x_H = sol.x
    pi_H = sol.duals["pi"]

    # Full primal solution (prolonged)
    full_x = np.zeros(A.shape[1])
    full_x[active] = x_H

    # Primal objective
    primal_obj = c @ full_x

    # Try to construct a feasible dual
    # For full dual feasibility, need: A^T π + s = c, s >= 0
    # Current π_H gives: s = c - A^T π_H
    s_full = c - A.T @ pi_H

    # Check dual feasibility violations
    dual_infeas = np.sum(np.maximum(0, -s_full))

    # Dual objective (if feasible): b^T π
    # But we need to adjust for infeasibility
    dual_obj_relaxed = b @ pi_H

    # Gap estimate: primal - dual gives upper bound on error
    # Add penalty for dual infeasibility
    gap = primal_obj - dual_obj_relaxed + dual_infeas

    return float(max(0, gap))


def _lp_estimator_second_order(A: np.ndarray, b: np.ndarray, c: np.ndarray,
                                active: List[int], sol: MasterSolution) -> float:
    """Second-order error estimate using Hessian of the Lagrangian.

    The first-order estimate is: η ≈ -λ^T r
    The second-order correction adds: (1/2) δz^T H δz
    where H is the Hessian of the Lagrangian.

    For LP, the Lagrangian is linear in x, so the Hessian w.r.t. primal is zero.
    But the KKT system itself has curvature due to complementarity x*s = 0.

    We approximate the second-order term using the complementarity violation.
    """

    A_H = A[:, active]
    c_H = c[active]
    x_H = sol.x
    pi_H = sol.duals["pi"]

    n_cols = A.shape[1]
    n_rows = A.shape[0]
    n_active = len(active)

    # First-order term (original estimator)
    reg = np.mean(x_H)
    s_H = np.full(n_active, reg)
    X_H_diag = np.diag(x_H)
    S_H_diag = np.diag(s_H)

    R_H_top = np.hstack([A_H, np.zeros((n_rows, n_rows)), np.zeros((n_rows, n_active))])
    R_H_mid = np.hstack([np.zeros((n_active, n_active)), A_H.T, np.eye(n_active)])
    R_H_bot = np.hstack([S_H_diag, np.zeros((n_active, n_rows)), X_H_diag])
    R_H_prime = np.vstack([R_H_top, R_H_mid, R_H_bot])

    J_grad_H = np.concatenate([c_H, np.zeros(n_rows), np.zeros(n_active)])
    lambda_H = np.linalg.solve(R_H_prime.T, J_grad_H)

    lambda_x_H = lambda_H[:n_active]
    lambda_pi = lambda_H[n_active:n_active+n_rows]
    lambda_s_H = lambda_H[n_active+n_rows:]

    lambda_x = np.zeros(n_cols)
    lambda_x[active] = lambda_x_H
    lambda_s = np.ones(n_cols) * np.mean(lambda_s_H)
    lambda_s[active] = lambda_s_H

    full_x = np.zeros(n_cols)
    full_x[active] = x_H
    s_full = np.zeros(n_cols)

    r1 = A @ full_x - b
    r2 = A.T @ pi_H + s_full - c
    r3 = full_x * s_full

    eta_first_order = -(lambda_pi @ r1 + lambda_s @ r2 + lambda_x @ r3)

    # Second-order correction
    # The KKT Hessian for complementarity is: H_comp = [[S, 0], [0, X]]
    # Estimate the state difference δz using reduced costs
    reduced_costs = c - A.T @ pi_H

    # Estimate primal state change for inactive columns
    delta_x = np.zeros(n_cols)
    for j in range(n_cols):
        if j not in active and reduced_costs[j] < 0:
            # Estimate x_j from reduced cost (heuristic)
            delta_x[j] = -reduced_costs[j] * 0.1

    # Second-order term: (1/2) δx^T * diag(s) * δx
    # Since s ≈ -reduced_cost for inactive, this gives:
    s_estimate = np.maximum(0, -reduced_costs)
    second_order_term = 0.5 * np.dot(delta_x, s_estimate * delta_x)

    eta = eta_first_order + second_order_term

    return float(eta)


def _lp_estimator_adaptive(A: np.ndarray, b: np.ndarray, c: np.ndarray,
                           active: List[int], sol: MasterSolution) -> float:
    """Adaptive estimator that switches based on problem state.

    - Early iterations (few columns): use dual-based gap estimate
    - Middle iterations: use first-order adjoint
    - Late iterations (near optimal): use second-order correction
    """

    n_cols = A.shape[1]
    n_active = len(active)
    completeness = n_active / n_cols

    if completeness < 0.3:
        # Early: use dual gap (more robust)
        return _lp_estimator_dual_based(A, b, c, active, sol)
    elif completeness > 0.8:
        # Late: use second-order (handles near-optimality better)
        return _lp_estimator_second_order(A, b, c, active, sol)
    else:
        # Middle: use first-order adjoint
        from experiments import _lp_estimator as _lp_estimator_orig
        return _lp_estimator_orig(A, b, c, active, sol)
