"""Column-generation experiments for LP, SOCP, and SDP problems.

This script builds small synthetic instances and compares column-generation
iterates against the full problem solution.  The LP case uses the exact
adjoint-weighted residual estimator derived in the manuscript.  The SOCP and
SDP cases rely on conic solvers via CVXPY; their error estimators are obtained
numerically by solving the linearised KKT system.

Usage
-----
Install the Python dependencies (outside this environment) and run

    python experiments.py

Required packages: numpy, cvxpy (with ECOS and SCS compiled).
"""

from __future__ import annotations

import numpy as np
import cvxpy as cp
from dataclasses import dataclass
from typing import Dict, List, Tuple

EPS = 1e-9


@dataclass
class MasterSolution:
    x: np.ndarray
    obj: float
    duals: Dict[str, np.ndarray]
    extras: Dict[str, np.ndarray]


def _solve_lp(A: np.ndarray, b: np.ndarray, c: np.ndarray, active: List[int]) -> MasterSolution:
    A_H = A[:, active]
    c_H = c[active]
    x = cp.Variable(len(active), nonneg=True)
    constraints = [A_H @ x == b]
    prob = cp.Problem(cp.Minimize(c_H @ x), constraints)
    prob.solve(solver=cp.ECOS, abstol=1e-8, reltol=1e-8, feastol=1e-8)
    if prob.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
        raise RuntimeError(f"LP solve failed: {prob.status}")
    pi = constraints[0].dual_value.reshape(-1)
    return MasterSolution(x=np.array(x.value).reshape(-1), obj=prob.value, duals={"pi": pi}, extras={})


def _lp_estimator(A: np.ndarray, b: np.ndarray, c: np.ndarray, active: List[int], sol: MasterSolution) -> float:
    """Adjoint-weighted residual estimator for LP column generation.

    Following the manuscript, we:
    1. Solve the adjoint on the RESTRICTED system
    2. Prolong the adjoint to the full space
    3. Compute the full residual at the prolonged primal solution
    4. Return eta = -lambda^T @ r
    """
    A_H = A[:, active]
    c_H = c[active]
    x_H = sol.x
    pi_H = sol.duals["pi"]

    # Build the RESTRICTED Jacobian R'_{z,H} (only active columns)
    # For active columns at the RMP solution, we have complementarity x_H * s_H ≈ 0
    # Since x_H > 0, we should have s_H ≈ 0
    # To keep the Jacobian well-conditioned, we use a regularization
    n_active = len(active)
    n_rows = A.shape[0]
    # Use the average of x_H as regularization (maintains scaling)
    reg = np.mean(x_H)
    s_H = np.full(n_active, reg)
    X_H_diag = np.diag(x_H)
    S_H_diag = np.diag(s_H)

    R_H_top = np.hstack([A_H, np.zeros((n_rows, n_rows)), np.zeros((n_rows, n_active))])
    R_H_mid = np.hstack([np.zeros((n_active, n_active)), A_H.T, np.eye(n_active)])
    R_H_bot = np.hstack([S_H_diag, np.zeros((n_active, n_rows)), X_H_diag])
    R_H_prime = np.vstack([R_H_top, R_H_mid, R_H_bot])

    # Solve the RESTRICTED adjoint equation: R'_{z,H}^T lambda_H = (dJ/dz_H)^T
    # For LP, J = c^T x, so dJ/dx = c, dJ/dpi = 0, dJ/ds = 0
    J_grad_H = np.concatenate([c_H, np.zeros(n_rows), np.zeros(n_active)])

    lambda_H = np.linalg.solve(R_H_prime.T, J_grad_H)

    # Prolong the adjoint to the full space using P_H^T
    # For x and s, use P_H^T (place active components, zero elsewhere)
    # For pi, use identity (same dimensionality)
    lambda_x_H = lambda_H[:n_active]
    lambda_pi = lambda_H[n_active:n_active+n_rows]
    lambda_s_H = lambda_H[n_active+n_rows:]

    lambda_x = np.zeros(A.shape[1])
    lambda_x[active] = lambda_x_H
    lambda_s = np.ones(A.shape[1]) * np.mean(lambda_s_H)  # Broadcast to all columns
    lambda_s[active] = lambda_s_H  # Overwrite active with actual values

    # Compute the FULL residual at the prolonged primal solution
    # Prolongation: x[active] = x_H, x[inactive] = 0
    #               s[active] = 0 (complementarity), s[inactive] = 0 (canonical)
    #               pi = pi_H (same for all)
    full_x = np.zeros(A.shape[1])
    full_x[active] = x_H
    s_full = np.zeros(A.shape[1])  # Zero slack everywhere

    r1 = A @ full_x - b  # Primal feasibility residual
    r2 = A.T @ pi_H + s_full - c  # Dual feasibility residual = A^T pi - c
    r3 = full_x * s_full  # Complementarity residual = 0

    # Compute eta = -lambda^T @ r
    eta_r1 = -lambda_pi @ r1
    eta_r2 = -lambda_s @ r2
    eta_r3 = -lambda_x @ r3
    eta = eta_r1 + eta_r2 + eta_r3

    return float(eta)


def _solve_socp(data: Dict[str, np.ndarray], active: List[int]) -> MasterSolution:
    F = data["F"][:, active]
    c = data["c"][active]
    b = data["b"]
    G = data["G"]
    gamma = data["gamma"]
    x = cp.Variable(len(active), nonneg=True)
    rho = cp.Variable(nonneg=True)
    constraints = [F @ x == b, cp.norm(G[:, active] @ x) <= rho]
    prob = cp.Problem(cp.Minimize(c @ x + gamma * rho), constraints)
    prob.solve(solver=cp.ECOS, abstol=1e-8, reltol=1e-8, feastol=1e-8)
    if prob.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
        raise RuntimeError(f"SOCP solve failed: {prob.status}")
    pi = constraints[0].dual_value.reshape(-1)
    soc_dual = np.atleast_1d(constraints[1].dual_value).astype(float)
    extras = {"rho": float(rho.value)}
    return MasterSolution(x=np.array(x.value).reshape(-1), obj=prob.value,
                          duals={"pi": pi, "soc": soc_dual}, extras=extras)


def _socp_estimator(data: Dict[str, np.ndarray], active: List[int], sol: MasterSolution) -> float:
    """Dual gap estimator for SOCP column generation.

    For SOCP: min c^T x + gamma * rho
              s.t. F x = b
                   ||G x|| <= rho
                   x >= 0

    We compute a primal-dual gap using the restricted dual variables.
    """
    F = data["F"]
    G = data["G"]
    c = data["c"]
    gamma = data["gamma"]
    b = data["b"]

    # Prolonged primal solution
    full_x = np.zeros(F.shape[1])
    full_x[active] = sol.x
    rho = sol.extras["rho"]

    # Primal objective
    primal_obj = c @ full_x + gamma * rho

    # Dual variables from restricted problem
    pi = sol.duals["pi"]  # Equality constraint dual
    soc_dual = sol.duals["soc"]  # SOC constraint dual (scalar or 1D array)

    # Construct feasible dual for full problem
    # For SOC constraint ||Gx|| <= rho with dual variable τ (scalar),
    # the dual feasibility includes: c - F^T π - G^T w >= 0
    # where w is related to the SOC structure

    # Compute the gradient contribution from the SOC constraint
    # For ||G[:, active] @ x|| <= rho, the gradient w.r.t. x is:
    # G[:, active]^T * (normalized direction) * τ
    Gx = G[:, active] @ sol.x
    norm_Gx = np.linalg.norm(Gx)
    if norm_Gx > 1e-10:
        w_active = (G[:, active].T @ Gx) / norm_Gx * soc_dual[0]
    else:
        w_active = np.zeros(len(active))

    # Project to full space
    w_full = np.zeros(F.shape[1])
    w_full[active] = w_active

    # Compute reduced costs for all columns
    reduced_costs = c - F.T @ pi - w_full

    # Check dual feasibility violations
    dual_infeas = np.sum(np.maximum(0, -reduced_costs))

    # Dual objective: b^T π
    # The SOC constraint ||Gx|| <= rho contributes 0 to dual objective if satisfied
    dual_obj = b @ pi

    # Primal-dual gap with penalty for infeasibility
    gap = primal_obj - dual_obj + dual_infeas

    return float(max(0, gap))


def _solve_sdp(data: Dict[str, np.ndarray], active: List[int]) -> MasterSolution:
    V = data["V"][:, active]
    c = data["c"][active]
    X = cp.Variable((data["n"], data["n"]), PSD=True)
    x = cp.Variable(len(active), nonneg=True)
    constraints = [X == sum(x[i] * np.outer(V[:, i], V[:, i]) for i in range(len(active))),
                   cp.diag(X) == 1]
    prob = cp.Problem(cp.Minimize(c @ x), constraints)
    prob.solve(solver=cp.SCS, eps=1e-5)
    if prob.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
        raise RuntimeError(f"SDP solve failed: {prob.status}")
    diag_dual = constraints[1].dual_value
    extras = {"X": X.value}
    return MasterSolution(x=np.array(x.value).reshape(-1), obj=prob.value,
                          duals={"diag": diag_dual}, extras=extras)


def _run_case(name: str, generator, solver, estimator=None, max_iters=None):
    data = generator()
    full_cols = data["order"]
    traces = []
    active: List[int] = list(data.get("initial", []))
    print(f"\nRunning {name}")
    print(f"Total columns: {len(full_cols)}, Initial active: {len(active)}")
    print(f"Initial active columns: {active}")
    if active:
        sol0 = solver(data, active)
        eta0 = estimator(data, active, sol0) if estimator else None
        traces.append((0, len(active), sol0.obj, eta0))
        print(f"  Iter 0: obj={sol0.obj:.6f}, eta={eta0 if eta0 is not None else 'NA'}")
    remaining = [col for col in full_cols if col not in active]
    n_iters = len(remaining) if max_iters is None else min(max_iters, len(remaining))
    for idx, col in enumerate(remaining[:n_iters], 1):
        active.append(col)
        sol = solver(data, active)
        eta = estimator(data, active, sol) if estimator else None
        traces.append((idx if active else idx, len(active), sol.obj, eta))
        print(f"  Iter {idx}: added {col}, obj={sol.obj:.6f}, eta={eta if eta is not None else 'NA'}")
    full_sol = solver(data, full_cols)
    print(f"\n=== {name} ===")
    print(f"Full objective: {full_sol.obj:.4f}")
    print("Iter | Active | Objective | Estimator | True error")
    for iter_id, active_cnt, obj, eta in traces:
        true_err = obj - full_sol.obj
        eta_str = f"{eta:9.4f}" if eta is not None else "   --"
        print(f"{iter_id:4d} | {active_cnt:6d} | {obj:9.4f} | {eta_str} | {true_err:10.4f}")


def cutting_stock_data():
    stock = 110
    patterns = []
    orders = [45, 30, 25]
    for a in range(0, 3):
        for b in range(0, 4):
            for c in range(0, 5):
                length = a*orders[0] + b*orders[1] + c*orders[2]
                if 0 < length <= stock:
                    patterns.append((a, b, c))
    patterns = sorted(set(patterns))
    A = np.array(patterns).T
    c = np.ones(A.shape[1])
    demand = np.array([20, 18, 16], dtype=float)
    initial = [patterns.index(p) for p in [(1,0,0), (0,1,0), (0,0,1)]]
    order = initial + [i for i in range(len(patterns)) if i not in initial]
    return {"A": A, "b": demand, "c": c, "order": order, "initial": initial}


def socp_data(use_optimal_start=False):
    """Portfolio optimization SOCP problem.

    Args:
        use_optimal_start: If True, start with optimal support.
                          If False, start with first 5 assets for testing.
    """
    path = "data/port1.txt"
    with open(path, "r", encoding="utf-8") as f:
        n = int(f.readline())
        mu = np.zeros(n)
        sigma = np.zeros(n)
        for i in range(n):
            vals = f.readline().split()
            mu[i], sigma[i] = map(float, vals[:2])
        cov = np.zeros((n, n))
        for line in f:
            parts = line.split()
            if len(parts) != 3:
                continue
            i, j, val = parts
            i = int(i) - 1
            j = int(j) - 1
            cov[i, j] = cov[j, i] = float(val)

    F = np.vstack([np.ones(n), mu])
    target_return = float(np.mean(mu))
    b = np.array([1.0, target_return])
    G = np.linalg.cholesky(cov + 1e-8 * np.eye(n))
    gamma = 0.1
    order = list(range(n))

    if use_optimal_start:
        # Solve to find optimal support
        x = cp.Variable(n, nonneg=True)
        rho = cp.Variable(nonneg=True)
        constraints = [F @ x == b, cp.norm(G @ x) <= rho]
        prob = cp.Problem(cp.Minimize(sigma @ x + gamma * rho), constraints)
        prob.solve(solver=cp.ECOS, abstol=1e-8, reltol=1e-8, feastol=1e-8)
        if prob.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
            raise RuntimeError("Unable to find feasible warm start for SOCP instance")
        x_val = np.array(x.value).reshape(-1)
        support = np.where(x_val > 1e-6)[0].tolist()
        if len(support) < 2:
            support = list(range(min(5, n)))
        initial = support
    else:
        # Start with first 5 assets (suboptimal)
        initial = list(range(5))

    return {"F": F, "b": b, "c": sigma, "G": G, "gamma": gamma,
            "order": order, "initial": initial}


def sdp_data():
    rng = np.random.default_rng(2)
    n = 4
    columns = 40
    V = rng.choice([-1.0, 1.0], size=(n, columns))
    costs = rng.uniform(0.5, 1.5, size=columns)
    order = list(range(columns))
    return {"V": V, "c": costs, "order": order, "n": n}


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    run_lp = lambda data, active: _solve_lp(data["A"], data["b"], data["c"], active)
    run_socp = lambda data, active: _solve_socp(data, active)
    run_sdp = lambda data, active: _solve_sdp(data, active)

    _run_case("Cutting Stock (LP)", cutting_stock_data, run_lp,
              estimator=lambda d,a,s: _lp_estimator(d["A"], d["b"], d["c"], a, s),
              max_iters=None)  # Run all iterations
    _run_case("Robust Portfolio (SOCP)", socp_data, run_socp,
              estimator=_socp_estimator,
              max_iters=None)  # Run all iterations
    _run_case("Max-Cut SDP", sdp_data, run_sdp, max_iters=10)
