"""
prompts.py — v4: Curriculum-aware prompts for OptGen GRPO training.

Key features:
  - 5-stage curriculum: {3-7}, {8-12}, {13-17}, {18-22}, {23-25}
  - Vars and cons sampled INDEPENDENTLY within each stage
  - Bias toward more constraints than variables (real-world pattern)
  - Prompt includes reward function details (model knows what to maximize)
  - Messages in multimodal format for Qwen3.5 processor compatibility
"""

import json
import os
import random
from typing import List, Optional


# ──────────────────────────────────────────────────────────
# OptBNF Grammar Specification
# ──────────────────────────────────────────────────────────

OPTBNF_GRAMMAR_SPEC = """The OptBNF grammar is a formal specification language for Linear Programming (LP) problems. Every valid OptBNF formulation has exactly four sections, in this exact order:

1. PROBLEM HEADER
   Format: problem : LP <problem_name> ;
   - <problem_name> is a unique identifier using snake_case (e.g., lp_factory_optimization)

2. OBJECTIVE
   Format: objective : <sense> <linear_expression> ;
   - <sense> is either "minimize" or "maximize"
   - <linear_expression> is a sum of terms: coeff*x_variable_name
   - Variables MUST start with x_ prefix
   - Example: objective : maximize 200*x_widgets + 150*x_gadgets ;

3. CONSTRAINTS
   Format: subject to :
       <linear_expression> <operator> <rhs_value> ;  // optional comment
       ...
   - <operator> is one of: <=, >=
   - <rhs_value> is a numeric constant (NOT a variable expression)
   - Each constraint ends with a semicolon
   - Comments after // explain the constraint's real-world meaning
   - Example:
       3*x_widgets + 2*x_gadgets <= 120 ;  // raw material limit
       x_widgets >= 10 ;  // minimum production requirement

4. VARIABLE DECLARATIONS
   Format: variables :
       x_variable_name [lower_bound, upper_bound] continuous ;
       ...
   - lower_bound is typically 0
   - upper_bound is either a number or "inf" (unbounded)
   - All variables are "continuous" for LP problems
   - Example:
       x_widgets [0, inf] continuous ;
       x_gadgets [0, 50] continuous ;

CRITICAL RULES:
- Every variable used in the objective or constraints MUST be declared in the variables section.
- Variable names use x_ prefix followed by descriptive snake_case (e.g., x_labor_hours_monday).
- Coefficients can be integers or decimals (e.g., 0.5, 3.14, 1000).
- The RHS of each constraint must be a NUMERIC CONSTANT, never a variable expression.
- Each constraint must be INDEPENDENT — no constraint should be a scalar multiple of another.
- The problem must be feasible (constraints admit at least one solution) and bounded (optimal value is finite)."""


# ──────────────────────────────────────────────────────────
# Domain Pool
# ──────────────────────────────────────────────────────────

_DOMAIN_POOL = [
    "manufacturing plant scheduling",
    "logistics and distribution",
    "multi-echelon supply chain",
    "portfolio optimization under risk constraints",
    "agricultural crop allocation",
    "power grid energy dispatch",
    "hospital staffing and resource allocation",
    "telecommunications bandwidth allocation",
    "airline crew scheduling",
    "transportation network flow",
    "nutritional diet planning",
    "workforce shift optimization",
    "inventory management with storage limits",
    "multi-resource allocation",
    "chemical blending and mixing",
    "oil refinery production planning",
    "project selection under budget constraints",
    "water distribution network",
    "advertising campaign budget allocation",
    "mining extraction planning",
    "timber harvest scheduling",
    "fleet vehicle routing with capacity",
    "server load balancing across data centers",
    "pharmaceutical production scheduling",
    "steel cutting and material utilization",
]


# ──────────────────────────────────────────────────────────
# Curriculum Schedule: 5 Stages with Independent Sampling
# ──────────────────────────────────────────────────────────

# Each stage: (var_range, con_range)
# Constraint range is shifted right by 0-2 to bias toward more constraints
CURRICULUM_STAGES = [
    (list(range(3, 8)),  list(range(3, 8))),    # Stage 0: {3,4,5,6,7}
    (list(range(8, 13)), list(range(8, 13))),   # Stage 1: {8,9,10,11,12}
    (list(range(13, 18)), list(range(13, 18))), # Stage 2: {13,14,15,16,17}
    (list(range(18, 23)), list(range(18, 23))), # Stage 3: {18,19,20,21,22}
    (list(range(23, 26)), list(range(23, 26))), # Stage 4: {23,24,25}
]


def get_curriculum_stage(step: int, max_steps: int) -> int:
    """Determine which curriculum stage we're in based on training progress."""
    n_stages = len(CURRICULUM_STAGES)
    t = min(step, max_steps) / max_steps  # [0, 1]
    stage = int(t * n_stages)
    return min(stage, n_stages - 1)


def sample_curriculum_targets(step: int, max_steps: int) -> tuple:
    """
    Sample (n_vars, n_cons) independently from the current curriculum stage.
    
    Bias: constraints are sampled with a slight bias toward higher values
    to reflect real optimization scenarios where m >= n is common.
    
    Returns:
        (n_target_vars, n_target_constraints)
    """
    stage = get_curriculum_stage(step, max_steps)
    var_range, con_range = CURRICULUM_STAGES[stage]
    
    n_vars = random.choice(var_range)
    
    # Bias toward higher constraint counts:
    # Sample from con_range but with 50% chance of adding 0-2 extra (capped at 25)
    n_cons = random.choice(con_range)
    if random.random() < 0.5:
        n_cons = min(n_cons + random.randint(0, 2), 25)
    
    return n_vars, n_cons


# Legacy interface for backward compatibility
def get_curriculum_targets(step: int, max_steps: int = 750,
                           start_vars: int = 3, end_vars: int = 25,
                           start_cons: int = 3, end_cons: int = 25,
                           **kwargs) -> tuple:
    """Legacy: linear interpolation. Prefer sample_curriculum_targets() for v4."""
    return sample_curriculum_targets(step, max_steps)


# ──────────────────────────────────────────────────────────
# Prompt Builder
# ──────────────────────────────────────────────────────────

def build_system_prompt() -> str:
    """System prompt defining OptGen's role and grammar."""
    return f"""You are OptGen, an expert in operations research and mathematical optimization. You create realistic, well-posed Linear Programming (LP) problems expressed in OptBNF format.

You draw from deep knowledge of real-world optimization: manufacturing, logistics, finance, energy systems, healthcare operations, and more. Your problems have realistic coefficients, meaningful constraints, and clear optimization objectives.

## OptBNF Grammar

{OPTBNF_GRAMMAR_SPEC}

## Output Rules

Output ONLY the OptBNF formulation. Start with "problem :" and end with the last variable declaration. No explanations, no markdown, no other text."""


def build_generation_prompt(
    seed_examples: List[str],
    n_target_vars: int,
    n_target_constraints: int,
    domain: str,
) -> str:
    """
    Build prompt with explicit targets, reward details, and seed examples.
    The model is told exactly what it's being evaluated on.
    """
    # Include 1-2 short examples
    examples_text = ""
    for i, ex in enumerate(seed_examples[:2], 1):
        examples_text += f"\n<example_{i}>\n{ex}\n</example_{i}>\n"

    prompt = f"""Here are examples of LP problems in OptBNF format:
{examples_text}
Generate a NEW, original LP problem about **{domain}**.

SPECIFICATIONS:
- Exactly {n_target_vars} decision variables (each with a descriptive x_ name specific to {domain})
- Exactly {n_target_constraints} constraints (each modeling a real physical, budgetary, or operational limit)
- Use realistic numerical coefficients appropriate to the domain (e.g., costs in dollars, weights in kg, rates as percentages)
- Every constraint must be LINEARLY INDEPENDENT — no constraint should be a scalar multiple of another
- The problem MUST be feasible and bounded
- Mix constraint types where appropriate (both <= and >= constraints)
- Include meaningful // comments explaining what each constraint represents

HOW TO ENSURE FEASIBILITY (critical — your output is verified by a solver):
1. BOUND ALL VARIABLES with finite upper bounds. Use [0, U] not [0, inf]. Example: x_workers [0, 100] continuous ; This guarantees a bounded feasible region.
2. PICK A TEST POINT mentally. Before writing constraints, choose a simple point (e.g., all variables = 1, or all = 10) and verify it satisfies every constraint. If it doesn't, adjust the RHS values until it does.
3. CHECK CONSISTENCY of >= and <= constraints on the same variables. If you write x_a + x_b <= 50, do NOT also write x_a + x_b >= 60 — that's contradictory and will make the problem INFEASIBLE.
4. INCLUDE RESOURCE LIMITS (<=) and MINIMUM REQUIREMENTS (>=) that are compatible. A good pattern: set upper limits that are comfortably above any lower limits on the same quantities.

EVALUATION CRITERIA (how your output is scored):
1. FEASIBILITY (highest weight): Your constraints are given to an LP solver. The solver measures how much "slack" is needed to make your constraints satisfiable. If slack = 0, your problem is feasible and scores 1.0. If slack > 0, your score drops exponentially: score = exp(-slack). Even being CLOSE to feasible gives partial credit — much better than being wildly contradictory.
2. EXACT COUNTS: You will be penalized sharply for having the wrong number of variables or constraints. Count carefully before outputting.
3. NON-TRIVIALITY: Once feasible, your problem is also evaluated on whether the constraints are meaningfully tight. Simply setting all bounds to [0, 999999] with no real constraints produces a trivially feasible but uninteresting problem. The Chebyshev radius (size of the largest ball that fits inside the feasible region) is measured — smaller is better, meaning your constraints actually constrain the problem.
4. DIVERSITY: Use varied coefficients — don't repeat the same number everywhere. Real optimization problems have diverse parameters.

Start your output with "problem :" — nothing else before or after the OptBNF formulation."""

    return prompt


def build_prompt_for_step(
    seed_path: str,
    step: int,
    max_steps: int = 200,
    n_examples: int = 2,
    start_vars: int = 3, end_vars: int = 60,
    start_cons: int = 5, end_cons: int = 60,
) -> List[dict]:
    """
    Build a complete chat prompt for the given training step.
    Targets are computed from the curriculum schedule.

    Returns:
        List of message dicts for chat template.
    """
    n_vars, n_cons = get_curriculum_targets(step, max_steps,
                                            start_vars, end_vars,
                                            start_cons, end_cons)
    examples = load_seed_examples(seed_path, n_examples)
    domain = random.choice(_DOMAIN_POOL)

    system_msg = build_system_prompt()
    user_msg = build_generation_prompt(
        seed_examples=examples,
        n_target_vars=n_vars,
        n_target_constraints=n_cons,
        domain=domain,
    )

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


# Legacy interface (still used by train_optgen.py's initial dataset creation)
def build_prompt_for_training(
    seed_path: str,
    n_examples: int = 2,
    n_target_vars: int = 3,
    n_target_constraints: int = 5,
) -> List[dict]:
    """Build a prompt with explicit targets.
    
    Returns messages in multimodal content format for Qwen3.5 compatibility.
    """
    examples = load_seed_examples(seed_path, n_examples)
    domain = random.choice(_DOMAIN_POOL)

    system_msg = build_system_prompt()
    user_msg = build_generation_prompt(
        seed_examples=examples,
        n_target_vars=n_target_vars,
        n_target_constraints=n_target_constraints,
        domain=domain,
    )

    return [
        {"role": "system", "content": [{"type": "text", "text": system_msg}]},
        {"role": "user", "content": [{"type": "text", "text": user_msg}]},
    ]


# ──────────────────────────────────────────────────────────
# Seed Management
# ──────────────────────────────────────────────────────────

def load_seed_examples(seed_path: str, n_examples: int = 2) -> List[str]:
    """Load OptBNF examples from the seed file, randomly sampling n_examples."""
    with open(seed_path) as f:
        seeds = json.load(f)

    optbnf_list = [s['optbnf_formulation'] for s in seeds]

    if n_examples >= len(optbnf_list):
        return optbnf_list
    return random.sample(optbnf_list, n_examples)


def get_random_domains(n: int = 3) -> List[str]:
    """Get n random domain suggestions."""
    return random.sample(_DOMAIN_POOL, min(n, len(_DOMAIN_POOL)))


# ──────────────────────────────────────────────────────────
# Testing
# ──────────────────────────────────────────────────────────

if __name__ == '__main__':
    seed_path = os.path.join(os.path.dirname(__file__), '..', 'LPWP', 'seed_10_problems_final.json')

    print("=== Curriculum Schedule ===")
    for step in [0, 25, 50, 100, 150, 200]:
        v, c = get_curriculum_targets(step, 200)
        print(f"  Step {step:>3}: V_t={v:>2}, C_t={c:>2}")

    print("\n=== Sample Prompt (step=50) ===")
    messages = build_prompt_for_step(seed_path, step=50, max_steps=200)
    print(f"System prompt: {len(messages[0]['content'])} chars")
    print(f"User prompt: {len(messages[1]['content'])} chars")
    print("\n--- User prompt preview ---")
    print(messages[1]['content'][:800])
    print("...")
