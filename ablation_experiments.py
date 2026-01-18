# -*- coding: utf-8 -*-
"""
Runs an ablation grid for:
  - focal loss (alpha/gamma)
  - positional encoding (on/off)
  - fg_oversample
  - lambda_cac
  - pool_sizes

Uses your existing build_trainer_with_cac(...) from train_with_cac_adapter_focal.py

Features:
  - auto name generation (consistent + unique)
  - resume if checkpoint_latest.pth exists
  - optional extend-to-total-epochs on resume
  - skip if "checkpoint_final.pth" exists (configurable)
"""

import os
import sys
import itertools
from copy import deepcopy
from typing import Dict, Any, List, Tuple, Optional

# -------------------------
# 0) Import your trainer builder
# -------------------------
# Adjust this path to where train_with_cac_adapter_focal.py lives on Sherlock.
# If this file is in the SAME directory, you can just do:
#   from train_with_cac_adapter_focal import build_trainer_with_cac, load_cac_csv
#
# Otherwise keep sys.path.insert.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from train_with_cac_adapter_focal import build_trainer_with_cac, load_cac_csv  # noqa


# -------------------------
# 1) Global knobs
# -------------------------
DATASET_ID = "Dataset100_LDCTcropped"     # <-- update if needed
CONFIG = "3d_fullres"
FOLD = 0

# If you want to log/use CSV only for reference (your builder already supports None)
CAC_CSV = None

# Resume / skip behavior
SKIP_IF_FINAL_EXISTS = True
FINAL_CHECKPOINT_NAME = "checkpoint_final.pth"   # change if your trainer writes a different final name
LATEST_CHECKPOINT_NAME = "checkpoint_latest.pth"
BEST_CHECKPOINT_NAME = "checkpoint_best.pth"

# If resuming and you want to extend total epochs:
EXTEND_TOTAL_EPOCHS_ON_RESUME = True
RESUME_EXTEND_TO = 5000

# Optional: if you want to force a restart LR on resume (some nnU-Net configs decay to ~0)
FORCE_RESTART_LR_ON_RESUME = False
RESTART_LR = 1e-3


# -------------------------
# 2) Helpers
# -------------------------
def make_exp_name(exp: Dict[str, Any]) -> str:
    """
    Generate a consistent experiment name from hyperparams.
    """
    parts = []
    parts.append("pos" + ("1" if exp.get("use_positional", False) else "0"))
    parts.append("foc" + ("1" if exp.get("use_focal", False) else "0"))

    if exp.get("use_focal", False):
        parts.append(f"a{exp.get('focal_alpha', 0.25):.3f}".rstrip("0").rstrip("."))
        parts.append(f"g{exp.get('focal_gamma', 2.0):.3f}".rstrip("0").rstrip("."))

    parts.append(f"fg{exp.get('fg_oversample', 0.8):.2f}".rstrip("0").rstrip("."))
    parts.append(f"lam{exp.get('lambda_cac', 0.1):.3f}".rstrip("0").rstrip("."))

    pool_sizes = exp.get("pool_sizes", [1, 2, 4])
    parts.append("pool" + "_".join(str(p) for p in pool_sizes))

    # Optional tag
    if exp.get("tag"):
        parts.append(str(exp["tag"]))

    return "_".join(parts)


def build_grid_experiments(
    base: Dict[str, Any],
    grid: Dict[str, List[Any]],
) -> List[Dict[str, Any]]:
    """
    Create list of experiment dicts from a base dict + a param grid.
    """
    keys = list(grid.keys())
    values_product = itertools.product(*[grid[k] for k in keys])

    experiments = []
    for vals in values_product:
        exp = deepcopy(base)
        for k, v in zip(keys, vals):
            exp[k] = v
        if "name" not in exp or not exp["name"]:
            exp["name"] = make_exp_name(exp)
        experiments.append(exp)

    # Deduplicate by name (safety)
    seen = set()
    uniq = []
    for e in experiments:
        if e["name"] in seen:
            continue
        seen.add(e["name"])
        uniq.append(e)
    return uniq


def maybe_resume_and_extend(trainer, exp: Dict[str, Any], out_folder: str):
    """
    Resume logic:
      - If checkpoint_latest exists -> load + optionally extend total epochs
      - Else if checkpoint_best exists -> load
      - Else start from scratch
    """
    ckpt_latest = os.path.join(out_folder, LATEST_CHECKPOINT_NAME)
    ckpt_best = os.path.join(out_folder, BEST_CHECKPOINT_NAME)

    if os.path.isfile(ckpt_latest):
        print(f"[Resume] Found {LATEST_CHECKPOINT_NAME} -> resuming...", flush=True)
        trainer.load_checkpoint(ckpt_latest)
        print(f"[Resume] Current epoch: {getattr(trainer, 'current_epoch', 'NA')}", flush=True)

        if EXTEND_TOTAL_EPOCHS_ON_RESUME:
            new_total = int(exp.get("epochs", RESUME_EXTEND_TO))
            if new_total < RESUME_EXTEND_TO:
                new_total = RESUME_EXTEND_TO

            trainer.num_epochs = new_total
            if hasattr(trainer, "max_num_epochs"):
                trainer.max_num_epochs = new_total

            # Optional: force restart LR
            if FORCE_RESTART_LR_ON_RESUME:
                for pg in trainer.optimizer.param_groups:
                    pg["lr"] = RESTART_LR
                print(f"[Resume] Restart LR forced to {RESTART_LR}", flush=True)

            # Optional: rebuild scheduler for remaining epochs (works sometimes; nnU-Net may override)
            cur_epoch = getattr(trainer, "current_epoch", 0)
            remaining = max(new_total - int(cur_epoch), 0)
            print(f"[Resume] Extended to total_epochs={new_total} (remaining={remaining})", flush=True)

        return "resumed_latest"

    if os.path.isfile(ckpt_best):
        print(f"[Resume] Found {BEST_CHECKPOINT_NAME} -> resuming from best...", flush=True)
        trainer.load_checkpoint(ckpt_best)
        print(f"[Resume] Current epoch: {getattr(trainer, 'current_epoch', 'NA')}", flush=True)
        return "resumed_best"

    print("[Run] No checkpoint found -> starting from scratch", flush=True)
    return "scratch"


# -------------------------
# 3) Main
# -------------------------
def main():
    cac_map = load_cac_csv(CAC_CSV) if CAC_CSV else {}

    # ---- Base experiment config (defaults) ----
    base = {
        "name": "",                # will be auto-generated if blank
        "epochs": 1000,
        "lambda_cac": 0.1,
        "fg_oversample": 0.8,
        "pool_sizes": [1, 2, 4],

        "use_focal": True,
        "focal_alpha": 0.05,
        "focal_gamma": 1.0,

        "use_positional": True,
        # Optional free-form tag (e.g., "run1", "jan15")
        "tag": None,
    }

    # ---- Define your ablation grid here ----
    grid = {
        # Only sweep these 3 knobs
        "fg_oversample": [0.7, 0.8],
        "use_focal": [False, True],
    }
    
    experiments = build_grid_experiments(base, grid)

    print(f"\n[Grid] Total experiments: {len(experiments)}", flush=True)

    # ---- Run loop ----
    for idx, exp in enumerate(experiments, start=1):
        # Convert pool_sizes from tuple->list for your trainer
        if isinstance(exp.get("pool_sizes"), tuple):
            exp["pool_sizes"] = list(exp["pool_sizes"])

        exp_name = exp["name"] or make_exp_name(exp)

        print("\n" + "=" * 110)
        print(f"[{idx}/{len(experiments)}] Experiment: {exp_name}")
        print(f"  epochs={exp['epochs']}")
        print(f"  use_focal={exp['use_focal']}  alpha={exp.get('focal_alpha')}  gamma={exp.get('focal_gamma')}")
        print(f"  use_positional={exp['use_positional']}")
        print(f"  fg_oversample={exp['fg_oversample']}  lambda_cac={exp['lambda_cac']}")
        print(f"  pool_sizes={exp['pool_sizes']}")
        print("=" * 110, flush=True)

        trainer = build_trainer_with_cac(
            dataset_id=DATASET_ID,
            config=CONFIG,
            fold=FOLD,
            exp=exp,
            cac_map=cac_map,
        )

        out_folder = os.path.join(trainer.output_folder_base, f"fold_{FOLD}_{exp_name}")
        os.makedirs(out_folder, exist_ok=True)
        trainer.output_folder = out_folder

        # Skip completed
        final_ckpt = os.path.join(out_folder, FINAL_CHECKPOINT_NAME)
        if SKIP_IF_FINAL_EXISTS and os.path.isfile(final_ckpt):
            print(f"[Skip] Found {FINAL_CHECKPOINT_NAME} -> skipping {exp_name}", flush=True)
            continue

        print(f"[Run] Output folder: {out_folder}", flush=True)

        # Resume logic
        status = maybe_resume_and_extend(trainer, exp, out_folder)
        print(f"[Run] status={status}", flush=True)

        # Run training
        trainer.run_training()

        print(f"✅ Finished {exp_name}", flush=True)


if __name__ == "__main__":
    main()
