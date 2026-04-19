"""
reward.py — v4: GRPO-Compatible Reward Function for OptGen

Reward = R_parse × (W_feas × R_feas + W_count × R_count + W_div × R_div)

Components:
  R_parse:  Format gate {0, 0.5, 0.8, 1.0}  — multiplicative
  R_feas:   Feasibility [0, 1.0]              — additive, highest weight
  R_count:  Count match exp(-|diff|)           — additive, sharp penalty
  R_div:    Diversity [0, 1.0]                 — additive

Key design:
  - R_parse is a MULTIPLICATIVE GATE: if output doesn't parse, reward = 0
  - All other components are ADDITIVE: model gets signal from each independently
  - R_count uses exp(-|diff|) for sharp but smooth penalty
  - Feasibility gets highest weight (3.0) — it is the most important signal
  - Parallel constraints detected and penalized within R_feas
"""

import sys
import os
import re
import time
import math
import tempfile
import subprocess
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

# Add parent directory to path for M_to_C import
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'LPWP'))
from M_to_C import parse_m, generate_c, LPProblem


# ──────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────

@dataclass
class RewardConfig:
    """Configuration for the reward function."""
    # Curriculum targets (updated by CurriculumCallback every 10 steps)
    n_target_variables: int = 3
    n_target_constraints: int = 5

    # Solver
    solver_timeout: float = 60.0

    # Mitigation thresholds
    max_coefficient: float = 1e6
    parallel_cosine_threshold: float = 0.99  # |cos(a,b)| > this → parallel


# ──────────────────────────────────────────────────────────
# R_parse: Format Check {0, 0.5, 1.0}
# ──────────────────────────────────────────────────────────

def compute_format_reward(text: str) -> Tuple[float, Optional[LPProblem]]:
    """Parse LLM output as OptBNF. Returns (reward, parsed_problem)."""
    cleaned = _extract_optbnf(text)
    if not cleaned.strip():
        return 0.0, None

    try:
        prob = _lenient_parse_m(cleaned)
    except Exception:
        return 0.0, None

    has_objective = len(prob.objective_terms) > 0
    has_constraints = len(prob.constraints) > 0
    has_variables = len(prob.variables) > 0
    has_sense = prob.sense in ('minimize', 'maximize')

    if has_objective and has_constraints and has_variables and has_sense:
        obj_vars = {t.var for t in prob.objective_terms}
        con_vars = set()
        for c in prob.constraints:
            for t in c.terms:
                con_vars.add(t.var)
        declared_vars = {v.name for v in prob.variables}
        used_vars = obj_vars | con_vars

        if used_vars <= declared_vars:
            return 1.0, prob
        else:
            return 0.8, prob

    elif has_objective or has_constraints:
        return 0.5, prob
    else:
        return 0.0, None


def _lenient_parse_m(text: str) -> LPProblem:
    """Lenient wrapper that handles common LLM patterns (variable expressions on RHS)."""
    lines = text.strip().split('\n')
    normalized_lines = []
    in_constraints = False

    for line in lines:
        stripped = line.strip()

        if stripped.startswith('subject to'):
            in_constraints = True
            normalized_lines.append(line)
            continue

        if stripped.startswith('variables'):
            in_constraints = False
            normalized_lines.append(line)
            continue

        if in_constraints and ';' in stripped:
            comment = ""
            if '//' in stripped:
                parts = stripped.split('//', 1)
                constraint_part = parts[0].strip()
                comment = '  // ' + parts[1].strip()
            else:
                constraint_part = stripped

            constraint_part = constraint_part.rstrip(';').strip()

            reformatted = False
            for op in ['<=', '>=']:
                if op in constraint_part:
                    idx = constraint_part.index(op)
                    lhs = constraint_part[:idx].strip()
                    rhs = constraint_part[idx+2:].strip()

                    if re.search(r'x_\w+', rhs):
                        rhs_term_pattern = r'([+-]?)\s*(\d+\.?\d*|\d*\.?\d+)?\s*\*?\s*(x_\w+)'
                        rhs_matches = list(re.finditer(rhs_term_pattern, rhs))

                        if rhs_matches:
                            negated_parts = []
                            for m in rhs_matches:
                                sign = m.group(1).strip()
                                coeff = m.group(2)
                                var = m.group(3)
                                is_positive = (sign != '-')
                                neg_sign = '-' if is_positive else '+'
                                if coeff is None or coeff == '':
                                    negated_parts.append(f" {neg_sign} {var}")
                                else:
                                    negated_parts.append(f" {neg_sign} {coeff}*{var}")

                            new_lhs = lhs + ''.join(negated_parts)
                            normalized_line = f"    {new_lhs} {op} 0 ;{comment}"
                            normalized_lines.append(normalized_line)
                            reformatted = True
                    break

            if not reformatted:
                normalized_lines.append(line)
        else:
            normalized_lines.append(line)

    normalized_text = '\n'.join(normalized_lines)
    return parse_m(normalized_text)


def _extract_optbnf(text: str) -> str:
    """Extract OptBNF content from LLM output."""
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()

    code_block = re.search(r'```(?:optbnf|text|)?\s*\n(.*?)```', text, re.DOTALL)
    if code_block:
        return code_block.group(1).strip()

    problem_start = re.search(r'(problem\s*:\s*LP\s+\S+\s*;.*)', text, re.DOTALL | re.IGNORECASE)
    if problem_start:
        return problem_start.group(1).strip()

    problem_start2 = re.search(r'(problem\s*:.*)', text, re.DOTALL | re.IGNORECASE)
    if problem_start2:
        return problem_start2.group(1).strip()

    return text.strip()


# ──────────────────────────────────────────────────────────
# R_feas: Feasibility [0, 1.0] — with parallel detection
# ──────────────────────────────────────────────────────────

def compute_feasibility(prob: LPProblem, config: RewardConfig) -> Tuple[float, Optional[float]]:
    """
    Solve the LP and return (r_feas, solve_time_seconds).

    R_feas levels:
      1.0 — OPTIMAL
      0.6 — UNBOUNDED (valid structure, missing bound)
      0.3 — INFEASIBLE, non-trivial structure (rank > 50% and no parallel constraints)
      0.15 — INFEASIBLE with parallel constraints
      0.1 — INFEASIBLE, trivial structure (low rank or badly formed)
      0.0 — Solver error or timeout
    """
    try:
        code = generate_c(prob)
    except Exception:
        return 0.0, None

    timed_code = _wrap_code_with_timing(code)

    try:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(timed_code)
            tmp_path = f.name

        result = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True, text=True,
            timeout=config.solver_timeout + 5
        )
        os.unlink(tmp_path)

        if result.returncode != 0:
            return 0.0, None

        stdout = result.stdout
        solve_time = _parse_solve_time(stdout, 0.0)

        if 'Status: Optimal' in stdout:
            return 1.0, solve_time
        elif 'Status: Unbounded' in stdout:
            return 0.6, solve_time

        # Infeasible — check quality of structure
        has_parallel = _has_parallel_constraints(prob, config)
        rank_ratio = _compute_rank_ratio(prob)

        if has_parallel:
            return 0.15, solve_time
        elif rank_ratio > 0.5:
            return 0.3, solve_time
        else:
            return 0.1, solve_time

    except subprocess.TimeoutExpired:
        try:
            os.unlink(tmp_path)
        except:
            pass
        return 0.5, config.solver_timeout  # Hard problem — partial credit
    except Exception:
        try:
            os.unlink(tmp_path)
        except:
            pass
        return 0.0, None


def _has_parallel_constraints(prob: LPProblem, config: RewardConfig) -> bool:
    """
    Detect parallel constraints: rows that are scalar multiples of each other.
    e.g., x+y<=5 and 2x+2y<=10 are parallel (same constraint, different scale).
    """
    if len(prob.constraints) < 2:
        return False

    all_vars = sorted({t.var for c in prob.constraints for t in c.terms})
    if not all_vars:
        return False

    var_idx = {v: i for i, v in enumerate(all_vars)}
    n_vars = len(all_vars)

    # Build augmented coefficient matrix [A | b] — include RHS
    rows = []
    for con in prob.constraints:
        row = np.zeros(n_vars + 1)
        for t in con.terms:
            if t.var in var_idx:
                row[var_idx[t.var]] = t.coeff
        row[-1] = con.rhs
        rows.append(row)

    rows = np.array(rows)

    # Normalize each row to unit norm
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    norms = np.where(norms < 1e-10, 1.0, norms)
    normalized = rows / norms

    # Check pairwise cosine similarity
    n = len(normalized)
    for i in range(n):
        for j in range(i + 1, n):
            cos_sim = abs(np.dot(normalized[i], normalized[j]))
            if cos_sim > config.parallel_cosine_threshold:
                return True

    return False


def _compute_rank_ratio(prob: LPProblem) -> float:
    """Compute rank(A) / n_constraints."""
    if len(prob.constraints) <= 1:
        return 1.0

    all_vars = sorted({t.var for c in prob.constraints for t in c.terms})
    if not all_vars:
        return 0.0

    var_idx = {v: i for i, v in enumerate(all_vars)}
    n_constraints = len(prob.constraints)
    n_vars = len(all_vars)

    A = np.zeros((n_constraints, n_vars))
    for i, con in enumerate(prob.constraints):
        for t in con.terms:
            if t.var in var_idx:
                A[i, var_idx[t.var]] = t.coeff

    rank = np.linalg.matrix_rank(A)
    return rank / n_constraints


def _wrap_code_with_timing(code: str) -> str:
    """Wrap PuLP code to measure solver time."""
    code = code.replace(
        'prob.solve(PULP_CBC_CMD(msg=0))',
        'import time as _t\n'
        '_t0 = _t.time()\n'
        'prob.solve(PULP_CBC_CMD(msg=0))\n'
        '_t1 = _t.time()\n'
        'print(f"SOLVE_TIME: {_t1-_t0:.6f}")'
    )
    return code


def _parse_solve_time(stdout: str, fallback: float) -> float:
    """Parse solve time from subprocess output."""
    for line in stdout.split('\n'):
        if line.startswith('SOLVE_TIME:'):
            try:
                return float(line.split(':')[1].strip())
            except:
                pass
    return fallback


# ──────────────────────────────────────────────────────────
# R_count: Sharp Exponential Count Match [0, 1.0]
#
#   R_count_vars = exp(-|n_actual - n_target|)
#   R_count_cons = exp(-|n_actual - n_target|)
#   R_count = 0.5 × R_count_vars + 0.5 × R_count_cons
#
#   Exact match → 1.0
#   Off by 1   → 0.37
#   Off by 2   → 0.14
#   Off by 3   → 0.05
#   Off by 5   → 0.007
#
#   Sharp but smooth — strong incentive for exact count compliance.
# ──────────────────────────────────────────────────────────

def compute_count_reward(n_v: int, n_c: int, config: RewardConfig) -> float:
    """
    Sharp exponential penalty for count mismatch.
    Returns [0, 1.0] where 1.0 = exact match on both.
    """
    diff_v = abs(n_v - config.n_target_variables)
    diff_c = abs(n_c - config.n_target_constraints)

    r_v = math.exp(-diff_v)
    r_c = math.exp(-diff_c)

    return 0.5 * r_v + 0.5 * r_c


# ──────────────────────────────────────────────────────────
# R_div: Diversity [0, 1.0]
# ──────────────────────────────────────────────────────────

def compute_diversity(prob: LPProblem) -> float:
    """
    R_div = 0.4 × CV_coefficients + 0.3 × matrix_density + 0.3 × type_mix
    """
    n_c = len(prob.constraints)
    n_v = len(prob.variables)

    # Coefficient of variation
    all_coeffs = []
    for t in prob.objective_terms:
        all_coeffs.append(abs(t.coeff))
    for c in prob.constraints:
        for t in c.terms:
            all_coeffs.append(abs(t.coeff))
        all_coeffs.append(abs(c.rhs))

    if len(all_coeffs) >= 2:
        coeff_std = float(np.std(all_coeffs))
        coeff_mean = float(np.mean(all_coeffs)) + 1e-8
        cv = min(coeff_std / coeff_mean, 3.0) / 3.0
    else:
        cv = 0.0

    # Constraint matrix density
    all_vars = {t.var for c in prob.constraints for t in c.terms}
    if n_c > 0 and len(all_vars) > 0:
        total_entries = n_c * len(all_vars)
        nonzero_entries = sum(len(c.terms) for c in prob.constraints)
        density = nonzero_entries / total_entries
    else:
        density = 0.0

    # Constraint type diversity
    if n_c > 0:
        sense_types = set(c.sense for c in prob.constraints)
        type_diversity = len(sense_types) / 3.0
    else:
        type_diversity = 0.0

    return 0.4 * cv + 0.3 * density + 0.3 * type_diversity


# ──────────────────────────────────────────────────────────
# R_solver: Solver Effort [0, ∞)
#
#   R_solver = log(1 + 1000 × solve_time)
#
#   Easy LP (0.001s): log(1 + 1) = 0.69
#   Medium LP (0.01s): log(1 + 10) = 2.40
#   Hard LP (0.1s):   log(1 + 100) = 4.62
#   Very hard (1.0s): log(1 + 1000) = 6.91
# ──────────────────────────────────────────────────────────

def compute_solver_reward(solve_time: Optional[float]) -> float:
    """Reward based on solver effort (proxy for iterations)."""
    if solve_time is None or solve_time <= 0:
        return 0.0
    return math.log(1.0 + 1000.0 * solve_time)


# ──────────────────────────────────────────────────────────
# Composite Reward (Additive with Multiplicative Parse Gate)
#
#   R(x) = R_parse × (W_feas × R_feas + W_count × R_count + W_div × R_div)
#
#   Weights:
#     W_feas  = 3.0  — feasibility is the MOST important signal
#     W_count = 2.0  — count compliance is next
#     W_div   = 1.0  — diversity is nice-to-have
#
#   Example (optimal, exact count, decent diversity):
#     = 1.0 × (3.0×1.0 + 2.0×1.0 + 1.0×0.6) = 5.6
#
#   Example (infeasible, exact count, good diversity):
#     = 1.0 × (3.0×0.3 + 2.0×1.0 + 1.0×0.8) = 3.7
#
#   Example (optimal, off-by-2, low diversity):
#     = 1.0 × (3.0×1.0 + 2.0×0.14 + 1.0×0.3) = 3.58
#
#   Bounded above at ~6.0, centered around 3.0 for learning.
# ──────────────────────────────────────────────────────────

W_FEAS = 3.0
W_COUNT = 2.0
W_DIV = 1.0


def compute_reward(text: str, config: RewardConfig = None) -> Dict:
    """Compute the full composite reward for a single LLM output."""
    if config is None:
        config = RewardConfig()

    result = {
        'r_format': 0.0,
        'r_feasible': 0.0,
        'r_count': 0.0,
        'r_diversity': 0.0,
        'has_parallel': False,
        'n_constraints': 0,
        'n_variables': 0,
        'solve_time': None,
        'reward': 0.0,
        'parse_success': False,
        'feasible': False,
    }

    # R_parse: Format gate (multiplicative)
    r_format, prob = compute_format_reward(text)
    result['r_format'] = r_format

    if r_format == 0.0 or prob is None:
        return result

    result['parse_success'] = True
    n_c = len(prob.constraints)
    n_v = len(prob.variables)
    result['n_constraints'] = n_c
    result['n_variables'] = n_v

    # R_count: Sharp exponential count match [0, 1]
    r_count = compute_count_reward(n_v, n_c, config)
    result['r_count'] = r_count

    # R_div: Diversity [0, 1]
    r_div = compute_diversity(prob)
    result['r_diversity'] = r_div

    # Check parallel constraints
    result['has_parallel'] = _has_parallel_constraints(prob, config)

    # R_feas: Feasibility (most expensive, do last)
    r_feas, solve_time = compute_feasibility(prob, config)
    result['r_feasible'] = r_feas
    result['solve_time'] = solve_time

    if r_feas >= 0.6:  # Optimal or unbounded
        result['feasible'] = True

    # Composite: Additive components with multiplicative parse gate
    reward = r_format * (W_FEAS * r_feas + W_COUNT * r_count + W_DIV * r_div)
    result['reward'] = reward

    return result


# ──────────────────────────────────────────────────────────
# Main: Standalone testing
# ──────────────────────────────────────────────────────────

if __name__ == '__main__':
    import json

    seed_path = os.path.join(os.path.dirname(__file__), '..', 'LPWP', 'seed_10_problems_final.json')
    with open(seed_path) as f:
        seeds = json.load(f)

    config = RewardConfig()
    print(f"Testing reward v4 on {len(seeds)} seed problems")
    print(f"Targets: V_t={config.n_target_variables}, C_t={config.n_target_constraints}")
    print(f"Weights: W_feas={W_FEAS}, W_count={W_COUNT}, W_div={W_DIV}\n")
    print(f"{'ID':>15} {'R_fmt':>6} {'R_feas':>7} {'R_cnt':>6} {'R_div':>6} {'Par':>4} {'#V':>3} {'#C':>3} {'REWARD':>8}")
    print("-" * 75)

    for seed in seeds:
        m_text = seed['optbnf_formulation']
        r = compute_reward(m_text, config)
        print(f"{seed['id']:>15} "
              f"{r['r_format']:>6.2f} "
              f"{r['r_feasible']:>7.2f} "
              f"{r['r_count']:>6.3f} "
              f"{r['r_diversity']:>6.3f} "
              f"{'Y' if r['has_parallel'] else 'N':>4} "
              f"{r['n_variables']:>3} "
              f"{r['n_constraints']:>3} "
              f"{r['reward']:>8.3f}")

    print(f"\nAll tests completed.")
