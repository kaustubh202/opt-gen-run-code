"""
slack_lp.py — Per-Constraint Slack LP Solver

Solves the minimum-slack feasibility LP with INDIVIDUAL slack variables
per constraint, giving a vector s* that shows exactly which constraints
are violated and by how much.

Mathematical formulation:
    min  Σ_i s_i
    s.t. For constraint i:
         If <=:  a_i^T x <= b_i + s_i
         If >=:  a_i^T x >= b_i - s_i
         s_i >= 0   ∀i
         lb <= x <= ub

Returns:
    s_vector:     list of per-constraint slack values (s_i*)
    total_slack:  Σ s_i*  (scalar — used as GRPO reward input)
    is_feasible:  total_slack < tol
    violated:     list of (index, s_i, constraint_text) for violated constraints
    reward:       exp(-alpha * total_slack)
"""

import math
import time
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

from pulp import (
    LpProblem, LpVariable, LpMinimize,
    lpSum, PULP_CBC_CMD, LpStatus, value
)

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'LPWP'))
from M_to_C import LPProblem as ParsedLP, Constraint, Term


@dataclass
class SlackResult:
    """Result from per-constraint slack LP."""
    s_vector: List[float]          # Per-constraint slack values
    total_slack: float             # Sum of all slacks
    is_feasible: bool              # True if total_slack < tol
    violated: List[Tuple[int, float, str]]  # (index, slack_val, constraint_str)
    reward: float                  # exp(-alpha * total_slack)
    solve_time: float              # Wall-clock seconds
    feasible_point: Optional[Dict[str, float]]  # x* values if feasible


def constraint_to_str(con: Constraint) -> str:
    """Convert a Constraint object to a readable string."""
    terms_str = " + ".join(f"{t.coeff}*{t.var}" for t in con.terms)
    return f"{terms_str} {con.sense} {con.rhs}"


def compute_per_constraint_slack(
    prob: ParsedLP,
    alpha: float = 0.1,
    timeout: float = 30.0,
    tol: float = 1e-6,
) -> SlackResult:
    """
    Solve the per-constraint slack LP.

    Args:
        prob: Parsed LP problem
        alpha: Sensitivity for reward = exp(-alpha * total_slack)
        timeout: Solver timeout in seconds
        tol: Tolerance for feasibility check

    Returns:
        SlackResult with all fields populated
    """
    try:
        lp = LpProblem("per_constraint_slack", LpMinimize)

        # Decision variables (from the parsed problem)
        pvars = {}
        for v in prob.variables:
            lb = v.lower if v.lower is not None else 0.0
            ub = v.upper  # None = unbounded
            pvars[v.name] = LpVariable(
                v.name, lowBound=lb, upBound=ub, cat="Continuous"
            )

        if not pvars:
            return SlackResult(
                s_vector=[], total_slack=float('inf'), is_feasible=False,
                violated=[], reward=0.0, solve_time=0.0, feasible_point=None
            )

        # Per-constraint slack variables
        n_cons = len(prob.constraints)
        slacks = [LpVariable(f"_s_{i}", lowBound=0, cat="Continuous")
                  for i in range(n_cons)]

        # Objective: minimize sum of slacks
        lp += lpSum(slacks)

        # Constraints with per-constraint slack
        for i, con in enumerate(prob.constraints):
            terms = []
            for t in con.terms:
                if t.var in pvars:
                    terms.append(t.coeff * pvars[t.var])
            if not terms:
                continue
            expr = lpSum(terms)

            if con.sense == "<=":
                # a^T x <= b + s_i
                lp += expr - slacks[i] <= con.rhs, f"slack_c{i}"
            elif con.sense == ">=":
                # a^T x >= b - s_i  →  a^T x + s_i >= b
                lp += expr + slacks[i] >= con.rhs, f"slack_c{i}"
            elif con.sense == "=":
                # a^T x = b ± s_i
                lp += expr - slacks[i] <= con.rhs, f"slack_eq_hi_{i}"
                lp += expr + slacks[i] >= con.rhs, f"slack_eq_lo_{i}"

        # Solve
        t0 = time.time()
        solver = PULP_CBC_CMD(msg=0, timeLimit=timeout)
        lp.solve(solver)
        solve_time = time.time() - t0

        if LpStatus[lp.status] != "Optimal":
            # This shouldn't happen if variables are bounded, but handle it
            return SlackResult(
                s_vector=[float('inf')] * n_cons,
                total_slack=float('inf'),
                is_feasible=False,
                violated=[(i, float('inf'), constraint_to_str(c))
                          for i, c in enumerate(prob.constraints)],
                reward=0.0,
                solve_time=solve_time,
                feasible_point=None,
            )

        # Extract results
        s_vector = [max(0.0, value(slacks[i]) or 0.0) for i in range(n_cons)]
        total_slack = sum(s_vector)
        is_feasible = total_slack < tol

        # Violated constraints
        violated = []
        for i, s_val in enumerate(s_vector):
            if s_val > tol:
                violated.append((i, s_val, constraint_to_str(prob.constraints[i])))

        # Feasible point (even if partially feasible — the relaxed solution)
        feasible_point = {name: value(var) or 0.0 for name, var in pvars.items()}

        reward = math.exp(-alpha * total_slack)

        return SlackResult(
            s_vector=s_vector,
            total_slack=total_slack,
            is_feasible=is_feasible,
            violated=violated,
            reward=reward,
            solve_time=solve_time,
            feasible_point=feasible_point,
        )

    except Exception as e:
        n_cons = len(prob.constraints)
        return SlackResult(
            s_vector=[float('inf')] * n_cons,
            total_slack=float('inf'),
            is_feasible=False,
            violated=[(i, float('inf'), constraint_to_str(c))
                      for i, c in enumerate(prob.constraints)],
            reward=0.0,
            solve_time=0.0,
            feasible_point=None,
        )


def compute_parallel_penalty(prob: ParsedLP, cosine_threshold: float = 0.99) -> float:
    """
    Compute penalty for parallel (redundant) constraints.

    Returns a value in [0, 1] where:
        1.0 = no parallel constraints (good)
        0.0 = all constraints are parallel (bad)

    Two constraints are parallel if |cos(a_i, a_j)| > cosine_threshold.
    """
    import numpy as np

    all_var_names = sorted(v.name for v in prob.variables)
    var_idx = {name: i for i, name in enumerate(all_var_names)}
    n = len(all_var_names)
    m = len(prob.constraints)

    if n == 0 or m <= 1:
        return 1.0

    # Build coefficient matrix
    A = np.zeros((m, n))
    for i, con in enumerate(prob.constraints):
        for t in con.terms:
            if t.var in var_idx:
                A[i, var_idx[t.var]] = t.coeff

    # Compute pairwise cosine similarities
    norms = np.linalg.norm(A, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)  # avoid division by zero
    A_norm = A / norms

    cosine_matrix = np.abs(A_norm @ A_norm.T)
    # Set diagonal to 0 (don't compare constraint with itself)
    np.fill_diagonal(cosine_matrix, 0.0)

    # Count parallel pairs
    n_parallel = np.sum(cosine_matrix > cosine_threshold) / 2  # symmetric
    n_pairs = m * (m - 1) / 2

    # Penalty: fraction of non-parallel pairs
    if n_pairs == 0:
        return 1.0
    return 1.0 - (n_parallel / n_pairs)


# ──────────────────────────────────────────────────────────
# Self-test
# ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    from M_to_C import parse_m

    # Test 1: Feasible LP
    feasible_lp = """problem : LP test_feasible ;
objective : maximize 3*x_v1 + 2*x_v2 ;
subject to :
    x_v1 + x_v2 <= 10 ;
    x_v1 >= 1 ;
    x_v2 >= 1 ;
variables :
    x_v1 [0, 20] continuous ;
    x_v2 [0, 20] continuous ;"""

    prob = parse_m(feasible_lp)
    result = compute_per_constraint_slack(prob)
    print("=== TEST 1: Feasible LP ===")
    print(f"  is_feasible: {result.is_feasible}")
    print(f"  s_vector: {result.s_vector}")
    print(f"  total_slack: {result.total_slack}")
    print(f"  reward: {result.reward:.4f}")
    print(f"  violated: {result.violated}")
    print(f"  feasible_point: {result.feasible_point}")
    assert result.is_feasible, "TEST 1 FAILED: should be feasible"
    print("  ✓ PASSED\n")

    # Test 2: Infeasible LP (contradictory)
    infeasible_lp = """problem : LP test_infeasible ;
objective : maximize 3*x_v1 + 2*x_v2 ;
subject to :
    x_v1 + x_v2 <= 5 ;
    x_v1 + x_v2 >= 20 ;
    x_v1 >= 1 ;
variables :
    x_v1 [0, 100] continuous ;
    x_v2 [0, 100] continuous ;"""

    prob = parse_m(infeasible_lp)
    result = compute_per_constraint_slack(prob)
    print("=== TEST 2: Infeasible LP ===")
    print(f"  is_feasible: {result.is_feasible}")
    print(f"  s_vector: {result.s_vector}")
    print(f"  total_slack: {result.total_slack}")
    print(f"  reward: {result.reward:.4f}")
    print(f"  violated: {result.violated}")
    assert not result.is_feasible, "TEST 2 FAILED: should be infeasible"
    assert len(result.violated) > 0, "TEST 2 FAILED: should have violations"
    print("  ✓ PASSED\n")

    # Test 3: Mildly infeasible
    mild_lp = """problem : LP test_mild ;
objective : minimize 2*x_v1 + 3*x_v2 + x_v3 ;
subject to :
    2*x_v1 + 3*x_v2 + x_v3 <= 50 ;
    x_v1 + x_v2 + x_v3 >= 60 ;
    x_v1 + 2*x_v2 <= 30 ;
variables :
    x_v1 [0, 20] continuous ;
    x_v2 [0, 20] continuous ;
    x_v3 [0, 20] continuous ;"""

    prob = parse_m(mild_lp)
    result = compute_per_constraint_slack(prob)
    print("=== TEST 3: Mildly Infeasible LP ===")
    print(f"  is_feasible: {result.is_feasible}")
    print(f"  s_vector: {result.s_vector}")
    print(f"  total_slack: {result.total_slack:.4f}")
    print(f"  reward: {result.reward:.4f}")
    for idx, sval, cstr in result.violated:
        print(f"  violated[{idx}]: s={sval:.4f}  {cstr}")
    print()

    # Test 4: Parallel constraints
    parallel_lp = """problem : LP test_parallel ;
objective : maximize 3*x_v1 + 2*x_v2 ;
subject to :
    2*x_v1 + 4*x_v2 <= 100 ;
    1*x_v1 + 2*x_v2 <= 50 ;
    3*x_v1 + 6*x_v2 <= 150 ;
    x_v1 + x_v2 <= 40 ;
variables :
    x_v1 [0, 50] continuous ;
    x_v2 [0, 50] continuous ;"""

    prob = parse_m(parallel_lp)
    penalty = compute_parallel_penalty(prob)
    print("=== TEST 4: Parallel Constraint Penalty ===")
    print(f"  penalty: {penalty:.4f} (1.0=good, 0.0=all parallel)")
    assert penalty <= 0.5, f"TEST 4 FAILED: should penalize parallel constraints, got {penalty}"
    print("  ✓ PASSED\n")

    # Test 5: Good constraints (no parallelism)
    good_lp = """problem : LP test_good ;
objective : maximize x_v1 + x_v2 + x_v3 ;
subject to :
    3*x_v1 + 1*x_v2 + 2*x_v3 <= 100 ;
    1*x_v1 + 4*x_v2 + 1*x_v3 <= 80 ;
    2*x_v1 + 1*x_v2 + 5*x_v3 <= 120 ;
variables :
    x_v1 [0, 50] continuous ;
    x_v2 [0, 50] continuous ;
    x_v3 [0, 50] continuous ;"""

    prob = parse_m(good_lp)
    result = compute_per_constraint_slack(prob)
    penalty = compute_parallel_penalty(prob)
    print("=== TEST 5: Good LP (feasible, diverse constraints) ===")
    print(f"  is_feasible: {result.is_feasible}")
    print(f"  s_vector: {result.s_vector}")
    print(f"  parallel_penalty: {penalty:.4f}")
    assert result.is_feasible, "TEST 5 FAILED: should be feasible"
    assert penalty > 0.9, f"TEST 5 FAILED: should have low parallelism, got {penalty}"
    print("  ✓ PASSED\n")

    print("All tests passed.")
