"""
ablation_study.py — Systematic Ablation Study for MetaHarness

Answers the question: "Which component of MetaHarness causes the improvement?"

Tests each component in isolation by training the SAME configuration with one
factor varied at a time. All other settings are held identical.

Components tested:
  1. Loss function:        cross_entropy  vs  focal_loss  vs  label_smoothing
  2. Class weights:        False  vs  True
  3. Augmentation:         none  vs  synonym_replace  vs  eda
  4. Scheduler:            linear  vs  cosine
  5. Epochs:               3  vs  5
  6. LLM Data Engine:      off  vs  on

Each configuration runs with 3 seeds (42, 123, 456) for statistical significance.

Output: experiments/ablation/ablation_results.csv
        + LaTeX table for the paper
        + Statistical significance tests (paired t-test)
"""

import argparse
import itertools
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from train import train_model
from utils import setup_logger, set_seed, save_json

logger = logging.getLogger("Ablation")


# ─────────────────────────────────────────────
# Base configuration — the "best" MetaHarness config from exp_005
# ─────────────────────────────────────────────

BASE_CONFIG = {
    "model_name":      "distilbert-base-uncased",
    "dataset_name":    "dair-ai/emotion",
    "num_labels":      6,
    "label_names":     ["sadness","joy","love","anger","fear","surprise"],
    "max_seq_length":  128,
    "batch_size":      16,
    "learning_rate":   2e-5,
    "epochs":          5,
    "warmup_ratio":    0.1,
    "weight_decay":    0.01,
    "dropout":         0.1,
    "loss":            "focal_loss",
    "class_weights":   True,
    "augmentation":    "synonym_replace",
    "optimizer":       "adamw",
    "scheduler":       "cosine",
    "gradient_clip":   1.0,
    "fp16":            False,
    # Data engine off by default in ablation
    "data_engine_enabled": False,
    # Required fields
    "label_smoothing":             0.1,
    "classifier_dropout":          0.1,
    "gradient_accumulation_steps": 1,
    "layerwise_lr_decay":          1.0,
}


# ─────────────────────────────────────────────
# Ablation variants — each toggles ONE component
# ─────────────────────────────────────────────

ABLATIONS = {
    # Baseline = the full best configuration
    "FULL_METAHARNESS": {},  # use BASE_CONFIG as-is

    # Loss function ablations
    "no_focal_loss":      {"loss": "cross_entropy"},
    "label_smoothing":    {"loss": "label_smoothing"},

    # Class weights ablation
    "no_class_weights":   {"class_weights": False},

    # Augmentation ablations
    "no_augmentation":    {"augmentation": "none"},
    "eda_instead_of_syn": {"augmentation": "eda"},

    # Scheduler ablation
    "linear_scheduler":   {"scheduler": "linear"},

    # Epoch ablation
    "epochs_3":           {"epochs": 3},

    # Data engine — additive (turn ON)
    "with_data_engine":   {"data_engine_enabled": True,
                           "data_engine_samples_per_class": 30},
}


# ─────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────

def run_single(cfg: dict, exp_dir: str) -> dict:
    """Run one training and return summary stats."""
    os.makedirs(exp_dir, exist_ok=True)
    save_json(cfg, os.path.join(exp_dir, "config.json"))

    start = time.time()
    try:
        result  = train_model(cfg, exp_dir)
        elapsed = time.time() - start
        metrics = result["test_metrics"]

        return {
            "macro_f1":     metrics["macro_f1"],
            "accuracy":     metrics["accuracy"],
            "per_class_f1": metrics["per_class_f1"],
            "train_time":   elapsed,
            "success":      True,
            "error":        "",
        }
    except Exception as e:
        elapsed = time.time() - start
        logger.error(f"Run failed: {e}")
        return {
            "macro_f1": None, "accuracy": None, "per_class_f1": {},
            "train_time": elapsed, "success": False, "error": str(e),
        }


def run_ablation(base_dir: str, seeds: list, variants: list = None):
    """
    Run all ablation variants with multiple seeds.
    Returns a long-format DataFrame with one row per (variant, seed).
    """
    if variants is None:
        variants = list(ABLATIONS.keys())

    Path(base_dir).mkdir(parents=True, exist_ok=True)
    all_rows = []

    total = len(variants) * len(seeds)
    counter = 0
    overall_start = time.time()

    for variant_name in variants:
        overrides = ABLATIONS[variant_name]

        for seed in seeds:
            counter += 1
            cfg         = dict(BASE_CONFIG)
            cfg.update(overrides)
            cfg["seed"] = seed

            exp_id  = f"{variant_name}_seed{seed}"
            exp_dir = os.path.join(base_dir, exp_id)

            logger.info("=" * 64)
            logger.info(f"[{counter}/{total}] {variant_name} | seed={seed}")
            logger.info(f"  overrides: {overrides if overrides else '(BASELINE)'}")
            logger.info("=" * 64)

            summary = run_single(cfg, exp_dir)
            summary["variant"] = variant_name
            summary["seed"]    = seed
            summary["overrides"] = json.dumps(overrides) if overrides else "baseline"
            all_rows.append(summary)

            # Save running CSV in case of crash
            df = pd.DataFrame(all_rows)
            df.to_csv(os.path.join(base_dir, "ablation_running.csv"), index=False)

            logger.info(
                f"  → macro_f1={summary['macro_f1']:.4f} "
                f"acc={summary['accuracy']:.4f} "
                f"time={summary['train_time']:.0f}s"
                if summary["success"]
                else f"  → FAILED: {summary['error'][:80]}"
            )

    total_time = time.time() - overall_start
    logger.info(f"\nTotal ablation time: {total_time/60:.1f} min")

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(base_dir, "ablation_results.csv"), index=False)
    return df


# ─────────────────────────────────────────────
# Analysis: aggregate, compute deltas, statistical tests
# ─────────────────────────────────────────────

def analyze_ablation(base_dir: str, df: pd.DataFrame = None):
    """
    Compute summary statistics and significance tests.
    Outputs:
      - ablation_summary.csv     (mean±std per variant)
      - ablation_significance.csv (paired t-tests vs FULL_METAHARNESS)
      - LaTeX table for paper
    """
    if df is None:
        path = os.path.join(base_dir, "ablation_results.csv")
        if not os.path.exists(path):
            logger.error(f"No results file at {path}")
            return None
        df = pd.read_csv(path)

    valid = df[df["macro_f1"].notna()].copy()

    # ── Aggregate per variant ─────────────────────────────────────────────
    agg = valid.groupby("variant").agg(
        n_runs=("seed", "count"),
        mean_f1=("macro_f1", "mean"),
        std_f1=("macro_f1", "std"),
        mean_acc=("accuracy", "mean"),
        std_acc=("accuracy", "std"),
        mean_time=("train_time", "mean"),
    ).reset_index()

    agg["std_f1"]  = agg["std_f1"].fillna(0)
    agg["std_acc"] = agg["std_acc"].fillna(0)

    # ── Delta from FULL_METAHARNESS ───────────────────────────────────────
    if "FULL_METAHARNESS" in agg["variant"].values:
        baseline_f1 = agg[agg["variant"] == "FULL_METAHARNESS"]["mean_f1"].iloc[0]
        agg["delta_f1"] = agg["mean_f1"] - baseline_f1
    else:
        agg["delta_f1"] = 0.0

    # ── Sort by impact ────────────────────────────────────────────────────
    agg = agg.sort_values("mean_f1", ascending=False).reset_index(drop=True)

    summary_path = os.path.join(base_dir, "ablation_summary.csv")
    agg.to_csv(summary_path, index=False)
    logger.info(f"\nAblation Summary:\n{agg.to_string(index=False)}")
    logger.info(f"Saved → {summary_path}")

    # ── Paired t-tests vs FULL_METAHARNESS ────────────────────────────────
    sig_rows = []
    if "FULL_METAHARNESS" in valid["variant"].values:
        base_runs = valid[valid["variant"] == "FULL_METAHARNESS"].sort_values("seed")

        for variant in valid["variant"].unique():
            if variant == "FULL_METAHARNESS":
                continue
            var_runs = valid[valid["variant"] == variant].sort_values("seed")

            # Match by seed
            merged = base_runs.merge(
                var_runs,
                on="seed",
                suffixes=("_base", "_var"),
            )
            if len(merged) < 2:
                continue

            t_stat, p_val = stats.ttest_rel(
                merged["macro_f1_base"], merged["macro_f1_var"]
            )

            sig_rows.append({
                "variant":          variant,
                "n_pairs":          len(merged),
                "mean_f1_delta":    (merged["macro_f1_var"] - merged["macro_f1_base"]).mean(),
                "t_statistic":      float(t_stat),
                "p_value":          float(p_val),
                "significant_p05":  p_val < 0.05,
                "significant_p01":  p_val < 0.01,
            })

    if sig_rows:
        sig_df = pd.DataFrame(sig_rows).sort_values("mean_f1_delta")
        sig_path = os.path.join(base_dir, "ablation_significance.csv")
        sig_df.to_csv(sig_path, index=False)
        logger.info(f"\nSignificance tests vs FULL_METAHARNESS:\n{sig_df.to_string(index=False)}")
        logger.info(f"Saved → {sig_path}")

    # ── LaTeX table ───────────────────────────────────────────────────────
    print_latex_table(agg)

    return agg


def print_latex_table(agg: pd.DataFrame):
    """Print LaTeX-ready ablation table for the paper."""
    print("\n" + "=" * 70)
    print("LaTeX ABLATION TABLE (copy into paper)")
    print("=" * 70)
    print("\\begin{table}[h]")
    print("\\centering")
    print("\\caption{Ablation study of MetaHarness components on DAIR-AI/Emotion. "
          "Each row shows results averaged over 3 seeds (42, 123, 456). "
          "$\\Delta$F1 measures performance change vs the full MetaHarness configuration.}")
    print("\\label{tab:ablation}")
    print("\\begin{tabular}{lcccc}")
    print("\\hline")
    print("Variant & Runs & Macro F1 ($\\mu \\pm \\sigma$) & Accuracy ($\\mu \\pm \\sigma$) & $\\Delta$F1 \\\\")
    print("\\hline")

    for _, row in agg.iterrows():
        variant_name = row["variant"].replace("_", "\\_")
        if row["variant"] == "FULL_METAHARNESS":
            variant_name = "\\textbf{FULL\\_METAHARNESS}"
        delta_str = f"{row['delta_f1']:+.4f}" if row["variant"] != "FULL_METAHARNESS" else "—"
        print(
            f"{variant_name} & {int(row['n_runs'])} & "
            f"{row['mean_f1']:.4f} $\\pm$ {row['std_f1']:.4f} & "
            f"{row['mean_acc']:.4f} $\\pm$ {row['std_acc']:.4f} & "
            f"{delta_str} \\\\"
        )

    print("\\hline")
    print("\\end{tabular}")
    print("\\end{table}")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="MetaHarness Ablation Study")
    p.add_argument("--base-dir", default="experiments/ablation",
                   help="Directory for ablation results")
    p.add_argument("--seeds",    type=int, nargs="+", default=[42, 123, 456],
                   help="Seeds to run (default: 42 123 456 for stat. sig.)")
    p.add_argument("--variants", nargs="+", default=None,
                   help=f"Variants to run. Default: all. Options: {list(ABLATIONS.keys())}")
    p.add_argument("--analyze-only", action="store_true",
                   help="Skip training, only generate summary + LaTeX from existing CSV")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    Path(args.base_dir).mkdir(parents=True, exist_ok=True)

    logger = setup_logger(
        "Ablation",
        log_file=os.path.join(args.base_dir, "ablation.log"),
    )

    logger.info("=" * 64)
    logger.info("MetaHarness Ablation Study")
    logger.info("=" * 64)
    logger.info(f"Variants: {args.variants or 'ALL'}")
    logger.info(f"Seeds:    {args.seeds}")
    logger.info(f"Total runs: {(len(args.variants) if args.variants else len(ABLATIONS)) * len(args.seeds)}")

    if args.analyze_only:
        analyze_ablation(args.base_dir)
    else:
        df = run_ablation(args.base_dir, args.seeds, args.variants)
        analyze_ablation(args.base_dir, df)
