"""Test the LP estimator on a simple problem where we can verify by hand."""

import numpy as np
import cvxpy as cp
from experiments import _lp_estimator, _solve_lp, MasterSolution

# Simple LP: min x1 + 2*x2 + 3*x3
#            s.t. x1 + x2 + x3 = 10
#                 x >= 0
# Optimal solution: x1 = 10, x2 = 0, x3 = 0, obj = 10

A = np.array([[1.0, 1.0, 1.0]])
b = np.array([10.0])
c = np.array([1.0, 2.0, 3.0])

print("="*60)
print("Simple LP Test")
print("="*60)
print(f"A = {A}")
print(f"b = {b}")
print(f"c = {c}")

# Solve with all columns (full problem)
full_sol = _solve_lp(A, b, c, [0, 1, 2])
print(f"\nFull problem (all columns):")
print(f"  x = {full_sol.x}")
print(f"  obj = {full_sol.obj:.6f}")
print(f"  pi = {full_sol.duals['pi']}")

# Solve with restricted columns [1, 2] (missing optimal column 0)
active = [1, 2]
restricted_sol = _solve_lp(A, b, c, active)
print(f"\nRestricted problem (columns {active}):")
print(f"  x_H = {restricted_sol.x}")
print(f"  obj = {restricted_sol.obj:.6f}")
print(f"  pi_H = {restricted_sol.duals['pi']}")

# Compute estimator
eta = _lp_estimator(A, b, c, active, restricted_sol)
true_error = restricted_sol.obj - full_sol.obj
print(f"\nError estimation:")
print(f"  Estimator η = {eta:.6f}")
print(f"  True error = {true_error:.6f}")
print(f"  Ratio = {eta/true_error if abs(true_error) > 1e-10 else 'N/A'}")

print("\n" + "="*60)
print("Manual verification:")
print("="*60)

# Manually compute the residual
pi_H = restricted_sol.duals['pi']
x_full = np.zeros(3)
x_full[active] = restricted_sol.x
s_full = np.zeros(3)

r1 = A @ x_full - b
r2 = A.T @ pi_H + s_full - c
r3 = x_full * s_full

print(f"Prolonged solution:")
print(f"  x_full = {x_full}")
print(f"  s_full = {s_full}")
print(f"  pi = {pi_H}")

print(f"\nResiduals:")
print(f"  r1 (primal feas) = {r1}")
print(f"  r2 (dual feas) = {r2}")
print(f"  r3 (complementarity) = {r3}")

print(f"\nReduced costs (should be negative for missing profitable columns):")
for j in range(3):
    rc = c[j] - A[:, j].T @ pi_H
    rc_val = rc if np.isscalar(rc) else rc[0]
    print(f"  Column {j}: reduced cost = {rc_val:.6f}, active = {j in active}")
