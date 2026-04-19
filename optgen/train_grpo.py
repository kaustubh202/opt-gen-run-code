"""
train_grpo.py — Curriculum GRPO training for OptGen.

7 overlapping curriculums (indexed 0–6):
  0: vars 3–7     1: vars 5–10    2: vars 8–13
  3: vars 11–16   4: vars 14–19   5: vars 17–22   6: vars 20–25

Usage:
    # Train curriculums 0 through 2 (3-7 → 5-10 → 8-13), 250 steps each:
    torchrun --nproc_per_node=2 optgen/train_grpo.py \
        --curriculum_from 0 --curriculum_to 2 --grpo_steps 250

    # Train only curriculum 3, with thinking enabled:
    torchrun --nproc_per_node=2 optgen/train_grpo.py \
        --curriculum_from 3 --curriculum_to 3 --grpo_steps 250 --enable_thinking

    # Single curriculum run (backward-compat with old --iteration flag):
    torchrun --nproc_per_node=2 optgen/train_grpo.py \
        --iteration 0 --grpo_steps 250

Architecture: IDENTICAL to exp_b.py (proven, working).
  - Colocate mode: vLLM and trainable model share each GPU
  - DDP via torchrun: 2 GPUs
  - LoRA rank 16
"""

import os
import sys
import json
import math
import time
import random
import shutil
import glob
import argparse
import datetime
import gc
import numpy as np
import torch
from datasets import Dataset

# Ensure parent directories are in path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'LPWP'))

from optgen.slack_lp import compute_per_constraint_slack, compute_parallel_penalty
from optgen.prompts import (
    build_system_prompt, build_generation_prompt,
    load_seed_examples, _DOMAIN_POOL,
)
from optgen.reward import compute_format_reward


# ──────────────────────────────────────────────────────────
# Curriculum Definitions
# ──────────────────────────────────────────────────────────

CURRICULUMS = [
    {"index": 0, "var_range": list(range(3,  8)),  "label": "3-7",   "max_tokens": 1024},
    {"index": 1, "var_range": list(range(5,  11)), "label": "5-10",  "max_tokens": 1536},
    {"index": 2, "var_range": list(range(8,  14)), "label": "8-13",  "max_tokens": 2048},
    {"index": 3, "var_range": list(range(11, 17)), "label": "11-16", "max_tokens": 3072},
    {"index": 4, "var_range": list(range(14, 20)), "label": "14-19", "max_tokens": 4096},
    {"index": 5, "var_range": list(range(17, 23)), "label": "17-22", "max_tokens": 5120},
    {"index": 6, "var_range": list(range(20, 26)), "label": "20-25", "max_tokens": 6144},
]

BASE_MODEL      = "Qwen/Qwen3.5-4B"
CKPT_DIR        = "./exp_c_checkpoints"
SEED_PATH       = os.path.join(os.path.dirname(__file__), '..', 'LPWP', 'seed_10_problems_final.json')

HF_SNAP_GLOB    = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/*"
)

# ──────────────────────────────────────────────────────────
# GRPO Hyperparameters (IDENTICAL to exp_b, proven working)
# ──────────────────────────────────────────────────────────

NUM_GENERATIONS = 8       # 4 per GPU under DDP
BATCH_SIZE      = 2       # per_device
GRAD_ACCUM      = 4       # effective global batch = 2*2GPUs*4 = 16
LEARNING_RATE   = 5e-5
LORA_RANK       = 16
TEMPERATURE     = 1.0
BETA_KL         = 0.02    # KL penalty
GRPO_STEPS      = 250     # default steps per curriculum

# Max completion length: per-curriculum (see CURRICULUMS["max_tokens"])
# With thinking enabled, max_tokens is doubled.
THINKING_MULTIPLIER = 2

# Reward parameters
ALPHA_SLACK     = 0.1     # exp(-alpha * total_slack)
ALPHA_VAR       = 1.0     # exp(-alpha * |actual_vars - target_vars|)
W_FEAS          = 0.8     # weight for feasibility reward
W_PARALLEL      = 0.2     # weight for parallel constraint penalty


# ──────────────────────────────────────────────────────────
# Adapter Key Fix
# ──────────────────────────────────────────────────────────

def _fix_adapter_keys(adapter_dir: str):
    """
    Fix adapter key naming mismatch from GRPOTrainer colocate mode.

    GRPOTrainer wraps the model, causing adapter keys to be saved with
    'model.language_model.layers' instead of 'model.layers'. This function
    remaps the keys in-place so PeftModel.from_pretrained can load them.
    """
    from safetensors.torch import load_file, save_file

    adapter_path = os.path.join(adapter_dir, "adapter_model.safetensors")
    if not os.path.exists(adapter_path):
        return

    weights = load_file(adapter_path)
    if not weights:
        return

    sample_key = next(iter(weights))
    if ".language_model." not in sample_key:
        return  # Already correct

    new_weights = {}
    for k, v in weights.items():
        new_k = k.replace(".language_model.", ".")
        new_weights[new_k] = v

    save_file(new_weights, adapter_path)
    print(f"    Fixed {len(new_weights)} adapter keys (removed .language_model. prefix)")


# ──────────────────────────────────────────────────────────
# Merge: LoRA → full safetensors (lang + visual + configs)
# ──────────────────────────────────────────────────────────

def merge_and_save(checkpoint_dir: str, base_model_path: str, output_dir: str):
    """
    Merge a LoRA checkpoint into the base model and save as a complete
    safetensors model (language backbone + visual encoder + all configs).

    This is the exact same logic as exp_c_sft.py's merge step, proven working.
    """
    from safetensors.torch import load_file as stload, save_file as stsave
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    print(f"\n  ── Merging LoRA → complete model ──")
    print(f"    Checkpoint : {checkpoint_dir}")
    print(f"    Base model : {base_model_path}")
    print(f"    Output     : {output_dir}")

    os.makedirs(output_dir, exist_ok=True)

    # Fix adapter keys
    _fix_adapter_keys(checkpoint_dir)

    # Load base + LoRA
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        base_model_path, torch_dtype=torch.bfloat16, device_map="cpu",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, checkpoint_dir, is_trainable=False)

    # Merge and save language backbone
    merged = model.merge_and_unload()
    merged.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Free merged model memory
    del merged, model, base
    gc.collect()

    # Copy visual encoder shard
    visual_shard_name = "model-00002-of-00002.safetensors"
    base_is_local = os.path.isdir(base_model_path)
    base_vis_shard = os.path.join(base_model_path, visual_shard_name) if base_is_local else None

    visual_keys = []
    if base_is_local and base_vis_shard and os.path.exists(base_vis_shard):
        shutil.copy2(base_vis_shard, os.path.join(output_dir, visual_shard_name))
        visual_keys = list(stload(base_vis_shard, device="cpu").keys())
    else:
        hf_snap = sorted(glob.glob(HF_SNAP_GLOB))[-1]
        orig_idx = json.load(open(os.path.join(hf_snap, "model.safetensors.index.json")))

        visual_by_shard = {}
        for key, shard in orig_idx["weight_map"].items():
            if "visual" in key:
                visual_by_shard.setdefault(shard, []).append(key)

        visual_tensors = {}
        for shard_file, keys in visual_by_shard.items():
            shard_data = stload(os.path.join(hf_snap, shard_file), device="cpu")
            for k in keys:
                visual_tensors[k] = shard_data[k]

        stsave(visual_tensors, os.path.join(output_dir, visual_shard_name))
        visual_keys = list(visual_tensors.keys())

    # Rename lang shard + build combined index
    lang_single = os.path.join(output_dir, "model.safetensors")
    lang_shard_name = "model-00001-of-00002.safetensors"
    if os.path.exists(lang_single):
        os.rename(lang_single, os.path.join(output_dir, lang_shard_name))

    lang_idx_path = os.path.join(output_dir, "model.safetensors.index.json")
    if os.path.exists(lang_idx_path):
        lang_idx = json.load(open(lang_idx_path))
        combined = {k: lang_shard_name if v == "model.safetensors" else v
                    for k, v in lang_idx["weight_map"].items()}
    else:
        lang_keys = list(stload(os.path.join(output_dir, lang_shard_name), device="cpu").keys())
        combined = {k: lang_shard_name for k in lang_keys}

    for k in visual_keys:
        combined[k] = visual_shard_name

    json.dump({"metadata": {}, "weight_map": combined},
              open(lang_idx_path, "w"), indent=2)

    # Copy configs from base model (or HF snapshot)
    config_src = base_model_path if base_is_local else sorted(glob.glob(HF_SNAP_GLOB))[-1]
    for fname in ["config.json", "generation_config.json",
                  "preprocessor_config.json", "video_preprocessor_config.json"]:
        src = os.path.join(config_src, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_dir, fname))

    print(f"    ✓ Saved complete model: {output_dir}  ({len(combined)} weights)")


# ──────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────

def get_model_path(curriculum_index: int) -> str:
    """Path to the saved merged model for a given curriculum index."""
    return os.path.join(CKPT_DIR, f"curriculum_{curriculum_index}")


def get_lora_dir(curriculum_index: int) -> str:
    """Path to the LoRA checkpoint output for a given curriculum."""
    return os.path.join(CKPT_DIR, f"lora_{curriculum_index}")


def get_log_prefix(curriculum_index: int) -> str:
    return f"train_curriculum_{curriculum_index}"


# ──────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────

def build_dataset(total_prompts: int, var_range: list, con_range: list) -> Dataset:
    """Generate prompts asking the model to create LP problems from scratch."""
    data = []
    for _ in range(total_prompts):
        n_vars = random.choice(var_range)
        n_cons = random.choice(con_range)
        domain = random.choice(_DOMAIN_POOL)
        examples = load_seed_examples(SEED_PATH, n_examples=2)

        system_msg = build_system_prompt()
        user_msg = build_generation_prompt(
            seed_examples=examples,
            n_target_vars=n_vars,
            n_target_constraints=n_cons,
            domain=domain,
        )

        prompt = [
            {"role": "system", "content": [{"type": "text", "text": system_msg}]},
            {"role": "user",   "content": [{"type": "text", "text": user_msg}]},
        ]
        data.append({
            "prompt": prompt,
            # Store targets for logging
            "_n_vars": n_vars,
            "_n_cons": n_cons,
            "_domain": domain,
        })

    return Dataset.from_list(data)


# ──────────────────────────────────────────────────────────
# Reward Function
# ──────────────────────────────────────────────────────────

STEP = [0]
CURRENT_CURRICULUM = [0]
ROLLING_STATS = []   # accumulates (parse_ok, feasible, reward, slack) per completion
EVAL_INTERVAL = 50   # print aggregate every N steps

def grpo_reward(completions, prompts=None, **kwargs):
    """
    Reward for GRPO training.

    For each completion:
      1. Parse gate: valid OptBNF?               → 0 if not
      2. Continuous feasibility: exp(-α * Σ s_i)  → [0, 1]
      3. Parallel constraint penalty              → [0, 1]
      4. Variable count penalty: exp(-α * |actual - target|)

    Reward = parse_gate × (W_FEAS × feasibility + W_PARALLEL × parallel_penalty) × var_penalty

    Logs: per-constraint s_vector, total_slack, reward, prompt, output text
    """
    current_step = STEP[0]
    rewards = []
    step_records = []
    text_records = []
    rank = int(os.environ.get("RANK", "0"))

    for ci, comp in enumerate(completions):
        # Extract text
        if isinstance(comp, list):
            text = comp[0].get("content", "") if comp else ""
        elif isinstance(comp, dict):
            text = comp.get("content", "")
        else:
            text = str(comp)

        record = {
            "step": current_step,
            "rank": rank,
            "idx": ci,
            "text_len": len(text),
        }
        text_record = {
            "step": current_step,
            "rank": rank,
            "idx": ci,
        }

        # Extract prompt text for logging
        prompt_text = ""
        if prompts is not None and ci < len(prompts):
            p = prompts[ci]
            if isinstance(p, list) and len(p) >= 2:
                user_content = p[-1].get("content", [])
                if isinstance(user_content, list):
                    prompt_text = " ".join(d.get("text", "") for d in user_content if isinstance(d, dict))
                else:
                    prompt_text = str(user_content)
        text_record["prompt"] = prompt_text

        # Step 1: Parse
        parse_score, prob = compute_format_reward(text)
        record["parse_ok"] = parse_score >= 0.8
        text_record["parse_ok"] = parse_score >= 0.8
        text_record["out_lp_text"] = text

        if parse_score < 0.8 or prob is None:
            rewards.append(0.0)
            record["reward"] = 0.0
            record["feasible"] = False
            record["s_vector"] = []
            record["total_slack"] = float("inf")
            text_record["feasible"] = False
            text_record["s_vector"] = []
            text_record["total_slack"] = float("inf")
            text_record["reward"] = 0.0
            step_records.append(record)
            text_records.append(text_record)
            continue

        # Step 2: Per-constraint slack
        slack_result = compute_per_constraint_slack(prob, alpha=ALPHA_SLACK)
        r_feas = slack_result.reward  # exp(-alpha * total_slack)

        # Step 3: Parallel constraint penalty
        r_parallel = compute_parallel_penalty(prob)

        # Step 4: Variable count penalty: exp(-ALPHA_VAR * |actual - target|)
        actual_n_vars = len(prob.variables)
        target_n_vars_list = kwargs.get('_n_vars', [])
        target_nv = target_n_vars_list[ci] if ci < len(target_n_vars_list) else actual_n_vars
        r_varcount = math.exp(-ALPHA_VAR * abs(actual_n_vars - target_nv))

        # Combined reward
        reward = parse_score * (W_FEAS * r_feas + W_PARALLEL * r_parallel) * r_varcount

        rewards.append(reward)

        record["reward"] = round(reward, 6)
        record["feasible"] = slack_result.is_feasible
        record["s_vector"] = [round(s, 4) for s in slack_result.s_vector]
        record["total_slack"] = round(slack_result.total_slack, 4)
        record["r_feas"] = round(r_feas, 4)
        record["r_parallel"] = round(r_parallel, 4)
        record["r_varcount"] = round(r_varcount, 4)
        record["n_vars"] = actual_n_vars
        record["n_vars_target"] = target_nv
        record["n_cons"] = len(prob.constraints)

        text_record["feasible"] = slack_result.is_feasible
        text_record["s_vector"] = record["s_vector"]
        text_record["total_slack"] = record["total_slack"]
        text_record["reward"] = record["reward"]

        step_records.append(record)
        text_records.append(text_record)

    # Log per-completion records
    log_prefix = get_log_prefix(CURRENT_CURRICULUM[0])
    if rank == 0:
        with open(f"{log_prefix}_rewards.jsonl", "a") as f:
            for r in step_records:
                f.write(json.dumps(r) + "\n")

        with open(f"{log_prefix}_outputs.jsonl", "a") as f:
            for r in text_records:
                f.write(json.dumps(r) + "\n")

    # Step summary
    n_parse = sum(1 for r in step_records if r.get("parse_ok"))
    n_feas = sum(1 for r in step_records if r.get("feasible"))
    n_total = len(step_records)
    mean_rew = np.mean(rewards) if rewards else 0.0
    mean_slack = np.mean([r["total_slack"] for r in step_records
                         if r["total_slack"] < float("inf")]) if step_records else 0.0

    if rank == 0:
        summary = {
            "step": current_step,
            "curriculum": CURRENT_CURRICULUM[0],
            "n_total": n_total,
            "n_parse": n_parse,
            "n_feasible": n_feas,
            "feas_rate": round(n_feas / max(n_total, 1), 4),
            "mean_reward": round(float(mean_rew), 6),
            "mean_slack": round(float(mean_slack), 4),
        }
        with open(f"{log_prefix}_summary.jsonl", "a") as f:
            f.write(json.dumps(summary) + "\n")

        print(f"  step={current_step:>3}  parse={n_parse}/{n_total}  "
              f"feas={n_feas}/{n_total}  mean_r={mean_rew:.4f}  "
              f"mean_s={mean_slack:.2f}  feas_rate={n_feas/max(n_total,1):.2f}",
              flush=True)

    # Accumulate rolling stats for periodic checkpoint summary
    for r in step_records:
        ROLLING_STATS.append({
            "parse_ok": r.get("parse_ok", False),
            "feasible": r.get("feasible", False),
            "reward": r.get("reward", 0.0),
            "total_slack": r.get("total_slack", float("inf")),
        })

    STEP[0] += 1

    # Every EVAL_INTERVAL steps, print aggregate checkpoint summary
    if rank == 0 and STEP[0] > 0 and STEP[0] % EVAL_INTERVAL == 0:
        n_samples = len(ROLLING_STATS)
        n_p = sum(1 for s in ROLLING_STATS if s["parse_ok"])
        n_f = sum(1 for s in ROLLING_STATS if s["feasible"])
        rews = [s["reward"] for s in ROLLING_STATS]
        slks = [s["total_slack"] for s in ROLLING_STATS if s["total_slack"] < float("inf")]
        avg_r = float(np.mean(rews)) if rews else 0.0
        avg_s = float(np.mean(slks)) if slks else 0.0

        print(f"\n  {'─'*60}")
        print(f"  CHECKPOINT @ step {STEP[0]}  (last {EVAL_INTERVAL} steps, {n_samples} samples)")
        print(f"    Parse rate  : {n_p}/{n_samples} = {n_p/max(n_samples,1):.1%}")
        print(f"    Feasibility : {n_f}/{n_samples} = {n_f/max(n_samples,1):.1%}")
        print(f"    Mean reward : {avg_r:.4f}")
        print(f"    Mean slack  : {avg_s:.2f}")
        print(f"  {'─'*60}\n")

        # Write checkpoint record to summary log
        log_prefix = get_log_prefix(CURRENT_CURRICULUM[0])
        ckpt_summary = {
            "type": "checkpoint",
            "step": STEP[0],
            "curriculum": CURRENT_CURRICULUM[0],
            "n_samples": n_samples,
            "parse_rate": round(n_p / max(n_samples, 1), 4),
            "feas_rate": round(n_f / max(n_samples, 1), 4),
            "mean_reward": round(avg_r, 6),
            "mean_slack": round(avg_s, 4),
        }
        with open(f"{log_prefix}_summary.jsonl", "a") as f:
            f.write(json.dumps(ckpt_summary) + "\n")

        ROLLING_STATS.clear()

    return rewards


# ──────────────────────────────────────────────────────────
# Train one curriculum
# ──────────────────────────────────────────────────────────

def train_curriculum(curriculum_index: int, grpo_steps: int, enable_thinking: bool):
    """
    Train a single curriculum stage:
      1. Load model from curriculum_{index-1} (or base if index=0)
      2. Run GRPO training with the curriculum's variable range
      3. Merge LoRA → save complete safetensors as curriculum_{index}
    """
    rank = int(os.environ.get("RANK", "0"))
    curriculum = CURRICULUMS[curriculum_index]
    var_range = curriculum["var_range"]
    con_range = var_range  # same range for constraints
    label = curriculum["label"]

    CURRENT_CURRICULUM[0] = curriculum_index
    STEP[0] = 0

    max_comp_len = curriculum["max_tokens"] * (THINKING_MULTIPLIER if enable_thinking else 1)

    # Scale batch size down for longer completions to prevent OOM.
    # Effective global batch stays the same: batch * n_gpus * grad_accum = 16
    if max_comp_len <= 1536:
        batch_size = BATCH_SIZE        # 2
        grad_accum = GRAD_ACCUM        # 4  → effective = 2*2*4 = 16
    elif max_comp_len <= 4096:
        batch_size = 1                 # halved
        grad_accum = GRAD_ACCUM * 2    # 8  → effective = 1*2*8 = 16
    else:
        batch_size = 1
        grad_accum = GRAD_ACCUM * 4    # 16 → effective = 1*2*16 = 32 (slightly larger but safe)

    # Determine input model
    if curriculum_index == 0:
        input_model = BASE_MODEL
    else:
        input_model = get_model_path(curriculum_index - 1)
        if not os.path.isdir(input_model):
            raise FileNotFoundError(
                f"Expected model at {input_model} from curriculum {curriculum_index - 1}. "
                f"Train curriculum {curriculum_index - 1} first."
            )

    lora_dir = get_lora_dir(curriculum_index)
    output_model_dir = get_model_path(curriculum_index)

    if rank == 0:
        print(f"\n{'='*70}")
        print(f"  CURRICULUM {curriculum_index} — vars {label}")
        print(f"{'='*70}")
        print(f"  Input model      : {input_model}")
        print(f"  LoRA output      : {lora_dir}")
        print(f"  Merged output    : {output_model_dir}")
        print(f"  Steps            : {grpo_steps}")
        print(f"  Vars             : {var_range}")
        print(f"  Cons             : {con_range}")
        print(f"  enable_thinking  : {enable_thinking}")
        print(f"  max_comp_len     : {max_comp_len}")
        print(f"  batch_size       : {batch_size}  (grad_accum={grad_accum}, effective={batch_size*2*grad_accum})")
        print(f"  Reward           : parse × ({W_FEAS}×feas + {W_PARALLEL}×parallel) × varcount")
        print(f"{'='*70}\n")

    # Dataset
    dataset = build_dataset(grpo_steps, var_range, con_range)
    if rank == 0:
        print(f"  Dataset: {len(dataset)} prompts")

    # LoRA config
    from peft import LoraConfig
    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_RANK * 2,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
        lora_dropout=0.0,
    )

    # Training config
    from trl import GRPOConfig, GRPOTrainer

    training_args = GRPOConfig(
        output_dir=lora_dir,
        max_steps=grpo_steps,

        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=LEARNING_RATE,
        bf16=True,
        gradient_checkpointing=True,

        logging_steps=1,
        save_steps=grpo_steps,  # save only at end
        save_total_limit=2,
        report_to="none",

        # GRPO-specific
        num_generations=NUM_GENERATIONS,
        max_completion_length=max_comp_len,
        temperature=TEMPERATURE,
        top_p=0.95,
        beta=BETA_KL,
        loss_type="grpo",

        # vLLM — colocate
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.25,

        # Thinking mode
        chat_template_kwargs={"enable_thinking": enable_thinking},

        model_init_kwargs={"torch_dtype": "bfloat16"},
        shuffle_dataset=False,
    )

    if rank == 0:
        print(f"  Creating GRPOTrainer...", flush=True)
        print(f"  Loading model: {input_model}")

    trainer = GRPOTrainer(
        model=input_model,
        args=training_args,
        train_dataset=dataset,
        reward_funcs=grpo_reward,
        peft_config=lora_config,
    )

    if rank == 0:
        print(f"  GRPOTrainer created.\n", flush=True)

    # Initialize log files
    log_prefix = get_log_prefix(curriculum_index)
    if rank == 0:
        for suffix in ["_rewards.jsonl", "_outputs.jsonl", "_summary.jsonl"]:
            fpath = f"{log_prefix}{suffix}"
            if not os.path.exists(fpath):
                open(fpath, "w").close()

    if rank == 0:
        print(f"  Starting at {datetime.datetime.now().strftime('%H:%M:%S')}...")
        print(f"  Watch: parse=X/{NUM_GENERATIONS}  feas=X/{NUM_GENERATIONS}  "
              f"mean_reward  mean_slack  feas_rate\n")

    # Train
    trainer.train()

    if rank == 0:
        print(f"\n  GRPO phase complete. LoRA saved to: {lora_dir}")

    # Find actual checkpoint dir (GRPOTrainer saves as checkpoint-N inside lora_dir)
    from transformers.trainer_utils import get_last_checkpoint
    checkpoint_dir = get_last_checkpoint(lora_dir)
    if checkpoint_dir is None:
        if os.path.exists(os.path.join(lora_dir, "adapter_config.json")):
            checkpoint_dir = lora_dir
        else:
            if rank == 0:
                print(f"  ERROR: No checkpoint found in {lora_dir}")
            return

    # Free trainer + GPU memory before merge
    del trainer
    gc.collect()
    torch.cuda.empty_cache()

    # Merge LoRA → complete safetensors (only on rank 0)
    if rank == 0:
        merge_and_save(
            checkpoint_dir=checkpoint_dir,
            base_model_path=input_model,
            output_dir=output_model_dir,
        )
        print(f"\n  ✓ Curriculum {curriculum_index} complete → {output_model_dir}")
        print(f"{'='*70}\n")

    # Barrier: all ranks must wait for rank 0 to finish merging
    # before the next curriculum tries to load the saved model.
    if torch.distributed.is_initialized():
        torch.distributed.barrier()


# ──────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Curriculum GRPO training for OptGen.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Curriculums:
  0: vars 3-7      1: vars 5-10     2: vars 8-13
  3: vars 11-16    4: vars 14-19    5: vars 17-22    6: vars 20-25

Examples:
  # Train curriculums 0 through 3 (orchestrator spawns torchrun per curriculum):
  python3 optgen/train_grpo.py --curriculum_from 0 --curriculum_to 3 --grpo_steps 250

  # With thinking:
  python3 optgen/train_grpo.py --curriculum_from 0 --curriculum_to 6 --enable_thinking

  # Single curriculum (called via torchrun, or auto-spawned by orchestrator):
  torchrun --nproc_per_node=2 optgen/train_grpo.py --iteration 2 --grpo_steps 250
""",
    )

    # Curriculum range (orchestrator mode — do NOT wrap with torchrun)
    parser.add_argument("--curriculum_from", type=int, default=None,
                        help="Start curriculum index (0-6)")
    parser.add_argument("--curriculum_to", type=int, default=None,
                        help="End curriculum index (0-6), inclusive")

    # Single curriculum (training mode — use with torchrun, or auto-spawned)
    parser.add_argument("--iteration", type=int, default=None,
                        help="Single curriculum index. Used by torchrun subprocess.")

    # Training
    parser.add_argument("--grpo_steps", type=int, default=GRPO_STEPS,
                        help=f"GRPO steps per curriculum (default: {GRPO_STEPS})")
    parser.add_argument("--enable_thinking", action="store_true", default=False,
                        help="Enable thinking/CoT mode (increases max_completion_length to 2048)")

    # GPU config (for orchestrator to pass to torchrun)
    parser.add_argument("--nproc", type=int, default=2,
                        help="Number of GPUs per curriculum (default: 2)")

    args = parser.parse_args()

    # ── Route: single curriculum (inside torchrun) ──
    if args.iteration is not None:
        ci = args.iteration
        if not (0 <= ci <= 6):
            parser.error(f"Curriculum index must be 0-6, got {ci}")

        # Check prerequisite model exists
        if ci > 0:
            prev_model = get_model_path(ci - 1)
            if not os.path.isdir(prev_model):
                parser.error(
                    f"Cannot train curriculum {ci}: "
                    f"expected model at {prev_model}. Train curriculum {ci-1} first."
                )

        rank = int(os.environ.get("RANK", "0"))
        os.makedirs(CKPT_DIR, exist_ok=True)

        if rank == 0:
            c = CURRICULUMS[ci]
            print(f"\n{'='*70}")
            print(f"  OPTGEN GRPO — CURRICULUM {ci} (vars {c['label']})")
            print(f"  Steps: {args.grpo_steps}  thinking: {args.enable_thinking}")
            print(f"{'='*70}\n")

        train_curriculum(ci, args.grpo_steps, args.enable_thinking)

        if rank == 0:
            print(f"\n  ✓ Curriculum {ci} done. Model: {get_model_path(ci)}")
        return

    # ── Route: multi-curriculum orchestrator (NOT inside torchrun) ──
    if args.curriculum_from is not None and args.curriculum_to is not None:
        c_from = args.curriculum_from
        c_to = args.curriculum_to

        # Validate
        if not (0 <= c_from <= 6) or not (0 <= c_to <= 6):
            parser.error(f"Curriculum indices must be 0-6, got {c_from}-{c_to}")
        if c_from > c_to:
            parser.error(f"--curriculum_from ({c_from}) must be <= --curriculum_to ({c_to})")
        if c_from > 0:
            prev_model = get_model_path(c_from - 1)
            if not os.path.isdir(prev_model):
                parser.error(
                    f"Cannot start from curriculum {c_from}: "
                    f"expected model at {prev_model}. Train earlier curriculums first."
                )

        os.makedirs(CKPT_DIR, exist_ok=True)

        print(f"\n{'='*70}")
        print(f"  OPTGEN CURRICULUM GRPO TRAINING (orchestrator)")
        print(f"{'='*70}")
        print(f"  Curriculums     : {c_from} → {c_to}")
        for i in range(c_from, c_to + 1):
            c = CURRICULUMS[i]
            print(f"    [{i}] vars {c['label']}")
        print(f"  Steps/curriculum: {args.grpo_steps}")
        print(f"  enable_thinking : {args.enable_thinking}")
        print(f"  nproc (GPUs)    : {args.nproc}")
        print(f"  Start time      : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*70}\n")

        # Find torchrun binary (same venv)
        import subprocess
        venv_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'opt')
        torchrun_bin = os.path.join(os.path.abspath(venv_dir), 'bin', 'torchrun')
        if not os.path.exists(torchrun_bin):
            torchrun_bin = shutil.which('torchrun')
        script_path = os.path.abspath(__file__)

        for ci in range(c_from, c_to + 1):
            c = CURRICULUMS[ci]
            print(f"\n{'─'*70}")
            print(f"  Launching curriculum {ci} (vars {c['label']})...")
            print(f"{'─'*70}\n")

            cmd = [
                torchrun_bin, f"--nproc_per_node={args.nproc}",
                script_path,
                "--iteration", str(ci),
                "--grpo_steps", str(args.grpo_steps),
            ]
            if args.enable_thinking:
                cmd.append("--enable_thinking")

            # Inherit env (FLASHINFER_DISABLE_VERSION_CHECK, PYTHONPATH, CUDA_VISIBLE_DEVICES etc.)
            result = subprocess.run(cmd, env=os.environ)

            if result.returncode != 0:
                print(f"\n  ✗ Curriculum {ci} FAILED (exit code {result.returncode})")
                print(f"  Stopping pipeline.")
                sys.exit(result.returncode)

            print(f"\n  ✓ Curriculum {ci} complete → {get_model_path(ci)}")

        print(f"\n{'='*70}")
        print(f"  ALL CURRICULUMS COMPLETE ({c_from} → {c_to})")
        print(f"  Final model: {get_model_path(c_to)}")
        print(f"  End time: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*70}\n")
        return

    parser.error("Specify either --curriculum_from/--curriculum_to or --iteration")


if __name__ == "__main__":
    main()

