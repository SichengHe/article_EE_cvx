"""Test estimator on real data files."""

import numpy as np
from experiments import _run_case, _solve_lp, _lp_estimator

def load_cap_problem(filename="data/cap71.txt"):
    """Load capacitated facility location problem.

    Format (from OR-Library):
    - Line 1: m (facilities), n (customers)
    - Lines 2 to m+1: capacity, fixed_cost
    - Lines m+2 onwards: assignment costs c_ij
    """
    with open(filename, "r") as f:
        m, n = map(int, f.readline().split())

        capacities = []
        fixed_costs = []
        for _ in range(m):
            cap, cost = map(float, f.readline().split())
            capacities.append(cap)
            fixed_costs.append(cost)

        # Read assignment costs (n values per line, continuing across lines)
        assignment_costs = []
        remaining = m * n
        while remaining > 0:
            line = f.readline().split()
            for val in line:
                assignment_costs.append(float(val))
                remaining -= 1
                if remaining == 0:
                    break

        assignment_costs = np.array(assignment_costs).reshape(m, n)

    print(f"Loaded capacitated facility location problem:")
    print(f"  {m} facilities, {n} customers")
    print(f"  Capacities: {capacities[:5]}{'...' if len(capacities) > 5 else ''}")
    print(f"  Fixed costs: {fixed_costs[:5]}{'...' if len(fixed_costs) > 5 else ''}")
    print(f"  Assignment costs shape: {assignment_costs.shape}")

    # For now, just return a simple formulation
    # This would need to be converted to a column generation format
    return {
        "m": m,
        "n": n,
        "capacities": np.array(capacities),
        "fixed_costs": np.array(fixed_costs),
        "assignment_costs": assignment_costs,
    }

def load_scp_problem(filename="data/scp41.txt"):
    """Load set covering problem.

    Format (from OR-Library):
    - Line 1: m (rows), n (columns)
    - Line 2: costs c_j for each column
    - Then for each row: number of covering columns, followed by column indices
    """
    with open(filename, "r") as f:
        m, n = map(int, f.readline().split())

        # Read costs - they continue across multiple lines
        costs = []
        while len(costs) < n:
            costs.extend(map(int, f.readline().split()))
        costs = np.array(costs[:n], dtype=float)

        # Read coverage matrix
        A = np.zeros((m, n))
        for i in range(m):
            line_parts = list(map(int, f.readline().split()))
            num_cols = line_parts[0]
            col_indices = line_parts[1:]

            # Indices might continue on next line
            while len(col_indices) < num_cols:
                col_indices.extend(map(int, f.readline().split()))

            for col_idx in col_indices[:num_cols]:
                A[i, col_idx - 1] = 1  # Convert to 0-indexed

    print(f"Loaded set covering problem:")
    print(f"  {m} constraints (rows to cover)")
    print(f"  {n} columns")
    print(f"  Costs range: [{costs.min():.0f}, {costs.max():.0f}]")
    print(f"  Coverage matrix density: {np.mean(A):.2%}")

    # For column generation, we'll use the standard form directly
    # Just return the subset of columns that form a feasible cover
    # Start with all columns, then iteratively remove

    # Find a greedy initial cover
    uncovered = set(range(m))
    initial = []
    while uncovered:
        # Find column covering most uncovered rows with best cost/coverage ratio
        best_col = None
        best_ratio = float('inf')
        for j in range(n):
            covered_by_j = set(np.where(A[:, j] > 0)[0]) & uncovered
            if covered_by_j:
                ratio = costs[j] / len(covered_by_j)
                if ratio < best_ratio:
                    best_ratio = ratio
                    best_col = j

        if best_col is not None:
            initial.append(best_col)
            uncovered -= set(np.where(A[:, best_col] > 0)[0])
        else:
            break

    # Just use the basic covering formulation directly without slacks
    # Since this is hard to formulate as equality constraints for column gen,
    # let's skip this for now and focus on the cutting stock problem
    print(f"  Initial greedy cover uses {len(initial)} columns")

    return None  # Skip for now

if __name__ == "__main__":
    print("="*60)
    print("Testing Set Covering Problem (SCP)")
    print("="*60)

    scp_data = load_scp_problem("data/scp41.txt")
    if scp_data is None:
        print("  Skipping set covering - inequality constraints not supported in current framework")

    print("\n" + "="*60)
    print("Capacitated Facility Location (for reference)")
    print("="*60)
    cap_data = load_cap_problem("data/cap71.txt")
