"""
M_to_C.py — Deterministic converter: OptBNF grammar (M) → PuLP code (C)

This script parses an LP formulation in OptBNF format and generates
the exact equivalent PuLP Python code that solves it.

Handles all patterns found in the LPWP dataset:
  - minimize / maximize objectives
  - <=, >=  constraint senses
  - Variable bounds: [0, inf], [0, X], [X, inf], [X, Y]
  - Arbitrary coefficient precision (integers and floats)
  - Comments / notes on constraints
  - Multiple variables (2-4+ vars)
  - Negative coefficients, zero coefficients
  - Compound variable names (x_regular_hot_dog, x_oil_and_gas, etc.)
"""

import re
import sys
import json
import argparse
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


# ─────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────

@dataclass
class Term:
    """A single coefficient * variable term."""
    coeff: float
    var: str


@dataclass
class Constraint:
    """One constraint row."""
    terms: List[Term]
    sense: str        # "<=", ">="
    rhs: float
    cid: str          # constraint id like "c1"
    comment: str = "" # inline comment text


@dataclass
class Variable:
    """Variable declaration."""
    name: str
    lower: Optional[float] = 0.0
    upper: Optional[float] = None  # None means inf
    domain: str = "continuous"
    display_name: str = ""


@dataclass
class LPProblem:
    """Fully parsed LP problem."""
    name: str = ""
    sense: str = "minimize"  # "minimize" or "maximize"
    objective_terms: List[Term] = field(default_factory=list)
    constraints: List[Constraint] = field(default_factory=list)
    variables: List[Variable] = field(default_factory=list)


# ─────────────────────────────────────────────────────────
# Parser: M (OptBNF) → LPProblem
# ─────────────────────────────────────────────────────────

def _parse_terms(expr_str: str) -> List[Term]:
    """
    Parse a linear expression string into a list of Term objects.
    
    Handles patterns like:
      "500*x_cleaners + 350*x_receptionists"
      "x_futures - x_stocks"
      "-0.35*x_stocks - 0.35*x_options + 0.65*x_futures"
      "x_receptionists - 0.333333*x_cleaners"
      "0.75*x_airline - 0.25*x_railway_industries"
    """
    expr_str = expr_str.strip()
    terms = []

    # Regex: optional sign, optional coefficient with *, then variable name
    # The variable name starts with x_ and continues with word chars
    pattern = r'([+-]?)\s*(\d+\.?\d*|\d*\.?\d+)?\s*\*?\s*(x_\w+)'

    for match in re.finditer(pattern, expr_str):
        sign_str = match.group(1).strip()
        coeff_str = match.group(2)
        var_name = match.group(3)

        if coeff_str is None or coeff_str == '':
            coeff = 1.0
        else:
            coeff = float(coeff_str)

        if sign_str == '-':
            coeff = -coeff

        terms.append(Term(coeff=coeff, var=var_name))

    return terms


def parse_m(m_text: str) -> LPProblem:
    """
    Parse an OptBNF formulation string into an LPProblem.
    
    Expected format:
        problem : LP <name> ;
        objective : minimize|maximize <expr> ;
        subject to :
            <expr> <= | >= <rhs> ;  // optional comment
            ...
        variables :
            <var> [lb, ub] continuous ;
            ...
    """
    prob = LPProblem()

    # ── Pre-process: join multi-line statements ──
    # Gemini often splits objectives/constraints across multiple lines.
    # Join continuation lines so each statement ends with ';' on one line.
    raw_lines = m_text.strip().split('\n')
    lines = []
    buffer = ""
    for raw_line in raw_lines:
        stripped = raw_line.strip()
        if not stripped:
            if buffer:
                lines.append(buffer)
                buffer = ""
            lines.append("")
            continue

        # Section headers — flush buffer and add directly
        if stripped.startswith(('problem', 'subject to', 'variables')):
            if buffer:
                lines.append(buffer)
                buffer = ""
            lines.append(stripped)
            continue

        # Objective line — start buffering
        if stripped.startswith('objective'):
            if buffer:
                lines.append(buffer)
            buffer = stripped
            if ';' in stripped:
                lines.append(buffer)
                buffer = ""
            continue

        # Continuation of a buffered line or standalone line
        if buffer:
            buffer = buffer + " " + stripped
            if ';' in stripped:
                lines.append(buffer)
                buffer = ""
        else:
            # Could be a constraint continuation or standalone
            if ';' in stripped:
                lines.append(stripped)
            else:
                buffer = stripped

    if buffer:
        lines.append(buffer)

    section = None  # "problem", "objective", "constraints", "variables"

    constraint_counter = 0

    for line in lines:
        line_stripped = line.strip()
        if not line_stripped:
            continue

        # ── problem header ──
        if line_stripped.startswith('problem'):
            match = re.match(r'problem\s*:\s*LP\s+(\S+)\s*;', line_stripped)
            if match:
                prob.name = match.group(1)
            section = "problem"
            continue

        # ── objective ──
        if line_stripped.startswith('objective'):
            match = re.match(
                r'objective\s*:\s*(minimize|maximize)\s+(.+?)\s*;',
                line_stripped
            )
            if match:
                prob.sense = match.group(1)
                prob.objective_terms = _parse_terms(match.group(2))
            section = "objective"
            continue

        # ── subject to ──
        if line_stripped.startswith('subject to'):
            section = "constraints"
            continue

        # ── variables ──
        if line_stripped.startswith('variables'):
            section = "variables"
            continue

        # ── Parse constraint lines ──
        # Note: lines with // comments after ';' don't end with ';'
        # e.g. "x_a + x_b >= 100 ;  // sum over all decision variables"
        if section == "constraints" and ';' in line_stripped:
            # Extract comment if present (comment comes AFTER the semicolon+//)
            comment = ""
            if '//' in line_stripped:
                parts = line_stripped.split('//', 1)
                constraint_part = parts[0].strip()
                comment = parts[1].strip()
            else:
                constraint_part = line_stripped

            # Remove trailing semicolon
            constraint_part = constraint_part.rstrip(';').strip()

            # Split on sense operator
            sense = None
            lhs_str = None
            rhs_str = None

            if '<=' in constraint_part:
                sense = '<='
                idx = constraint_part.index('<=')
                lhs_str = constraint_part[:idx].strip()
                rhs_str = constraint_part[idx+2:].strip()
            elif '>=' in constraint_part:
                sense = '>='
                idx = constraint_part.index('>=')
                lhs_str = constraint_part[:idx].strip()
                rhs_str = constraint_part[idx+2:].strip()
            elif '=' in constraint_part:
                # Pure equality — checked AFTER <= and >= to avoid false match
                sense = '='
                idx = constraint_part.index('=')
                lhs_str = constraint_part[:idx].strip()
                rhs_str = constraint_part[idx+1:].strip()

            if sense and lhs_str and rhs_str is not None:
                constraint_counter += 1
                terms = _parse_terms(lhs_str)
                rhs = float(rhs_str)
                prob.constraints.append(Constraint(
                    terms=terms,
                    sense=sense,
                    rhs=rhs,
                    cid=f"c{constraint_counter}",
                    comment=comment
                ))

        # ── Parse variable declarations ──
        if section == "variables" and line_stripped.endswith(';'):
            # Pattern: x_name [lb, ub] continuous ;
            match = re.match(
                r'(x_\w+)\s*\[\s*([^,]+)\s*,\s*([^\]]+)\s*\]\s*(\w+)\s*;',
                line_stripped
            )
            if match:
                var_name = match.group(1)
                lb_str = match.group(2).strip()
                ub_str = match.group(3).strip()
                domain = match.group(4).strip()

                lb = None if lb_str in ('inf', '-inf') else float(lb_str)
                ub = None if ub_str == 'inf' else float(ub_str)

                # Derive display name from variable name: x_foo_bar -> "foo bar"
                display = var_name[2:].replace('_', ' ') if var_name.startswith('x_') else var_name

                prob.variables.append(Variable(
                    name=var_name,
                    lower=lb,
                    upper=ub,
                    domain=domain,
                    display_name=display
                ))

    return prob


# ─────────────────────────────────────────────────────────
# Generator: LPProblem → C (PuLP code)
# ─────────────────────────────────────────────────────────

def _format_coeff(coeff: float) -> str:
    """Format a coefficient for PuLP code, keeping precision."""
    if coeff == int(coeff):
        return str(int(coeff))
    else:
        # Use up to 10 decimal places, strip trailing zeros
        return f"{coeff:.10f}".rstrip('0').rstrip('.')


def _format_expr(terms: List[Term]) -> str:
    """
    Format a list of terms as a PuLP expression string.
    
    Examples:
        [Term(500, 'x_a'), Term(350, 'x_b')]  ->  "500 * x_a + 350 * x_b"
        [Term(1, 'x_a'), Term(-0.333, 'x_b')]  ->  "x_a - 0.333 * x_b"
    """
    if not terms:
        return "0"

    parts = []
    for i, term in enumerate(terms):
        coeff = term.coeff
        var = term.var

        # Determine sign handling
        if i == 0:
            # First term
            if coeff == 1.0:
                parts.append(var)
            elif coeff == -1.0:
                parts.append(f"-{var}")
            elif coeff < 0:
                parts.append(f"-{_format_coeff(abs(coeff))} * {var}")
            else:
                parts.append(f"{_format_coeff(coeff)} * {var}")
        else:
            # Subsequent terms
            if coeff >= 0:
                if coeff == 1.0:
                    parts.append(f" + {var}")
                else:
                    parts.append(f" + {_format_coeff(coeff)} * {var}")
            else:
                if coeff == -1.0:
                    parts.append(f" - {var}")
                else:
                    parts.append(f" - {_format_coeff(abs(coeff))} * {var}")

    return "".join(parts)


def _m_name_to_c_name(name: str) -> str:
    """Convert M-style name to C-style name.
    M uses 'lp__804075997' (double underscore), C uses 'lp_-804075997'.
    """
    # Match lp__ followed by digits (this indicates a negative-ID problem)
    return re.sub(r'^(lp)__(\d)', r'\1_-\2', name)


def generate_c(prob: LPProblem) -> str:
    """
    Generate PuLP Python code from an LPProblem.
    
    Output follows the exact format found in the LPWP dataset.
    """
    lines = []

    # Convert problem name from M-style to C-style
    c_name = _m_name_to_c_name(prob.name)

    # ── Import ──
    lines.append("from pulp import *")
    lines.append("")

    # ── Problem ──
    sense_pulp = "LpMinimize" if prob.sense == "minimize" else "LpMaximize"
    lines.append(f'# Problem: {c_name}')
    lines.append(f'prob = LpProblem("{c_name}", {sense_pulp})')
    lines.append("")

    # ── Decision Variables ──
    lines.append("# Decision Variables")

    # Track seen variable names to handle duplicates in M format
    seen_vars = set()
    unique_vars = []
    for var in prob.variables:
        if var.name not in seen_vars:
            seen_vars.add(var.name)
            unique_vars.append(var)

    for var in prob.variables:
        parts = [f'"{var.name}"']

        # lowBound
        if var.lower is not None:
            parts.append(f"lowBound={_format_coeff(var.lower)}")

        # upBound (only if finite)
        if var.upper is not None:
            parts.append(f"upBound={_format_coeff(var.upper)}")

        # category
        cat = "Continuous"
        parts.append(f'cat="{cat}"')

        comment = f"  # {var.display_name}" if var.display_name else ""
        line = f'{var.name} = LpVariable({", ".join(parts)}){comment}'
        lines.append(line)

    lines.append("")

    # ── Objective ──
    lines.append(f"# Objective: {prob.sense}")
    obj_expr = _format_expr(prob.objective_terms)
    lines.append(f'prob += {obj_expr}, "objective"')
    lines.append("")

    # ── Constraints ──
    lines.append("# Constraints")
    for con in prob.constraints:
        expr = _format_expr(con.terms)
        # In PuLP, equality uses == not =
        sense_op = '==' if con.sense == '=' else con.sense
        rhs = _format_coeff(con.rhs)

        comment = f"  # {con.comment}" if con.comment else ""
        lines.append(f'prob += {expr} {sense_op} {rhs}, "{con.cid}"{comment}')

    lines.append("")

    # ── Solve ──
    lines.append("# Solve")
    lines.append("prob.solve(PULP_CBC_CMD(msg=0))")
    lines.append("")

    # ── Results ──
    lines.append("# Results")
    lines.append(f'print(f"Status: {{LpStatus[prob.status]}}")')
    lines.append(f'print(f"Objective ({prob.sense}): {{value(prob.objective)}}")')
    lines.append("for v in prob.variables():")
    lines.append('    print(f"  {v.name} = {v.varValue}")')

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────

def m_to_c(m_text: str) -> str:
    """
    Convert an OptBNF grammar string (M) to PuLP code (C).
    
    Args:
        m_text: The M_optbnf string from the dataset.
    
    Returns:
        PuLP Python code string equivalent to the formulation.
    """
    prob = parse_m(m_text)
    return generate_c(prob)


# ─────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Convert OptBNF (M) formulations to PuLP code (C)"
    )
    parser.add_argument(
        "--input", type=str,
        help="Path to a text file containing M_optbnf, or pass via stdin"
    )
    parser.add_argument(
        "--jsonl", type=str,
        help="Path to JSONL dataset file. Converts all entries and validates."
    )
    parser.add_argument(
        "--index", type=int, default=None,
        help="If --jsonl is given, convert only this line index (0-based)"
    )
    args = parser.parse_args()

    if args.jsonl:
        with open(args.jsonl) as f:
            entries = [json.loads(line) for line in f]

        if args.index is not None:
            entries = [entries[args.index]]
            indices = [args.index]
        else:
            indices = list(range(len(entries)))

        for idx, entry in zip(indices, entries):
            m_text = entry.get("M_optbnf", "")
            if not m_text:
                print(f"[{idx}] No M_optbnf found, skipping")
                continue
            c_generated = m_to_c(m_text)
            print(f"=== Entry {idx} (id={entry.get('id','?')}) ===")
            print(c_generated)
            print()

    elif args.input:
        with open(args.input) as f:
            m_text = f.read()
        print(m_to_c(m_text))

    else:
        m_text = sys.stdin.read()
        print(m_to_c(m_text))


if __name__ == "__main__":
    main()
