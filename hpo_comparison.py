"""
hpo_comparison.py — Hyperparameter Optimization Comparison Framework

Compares four HPO strategies on identical settings:
  1. Grid Search
  2. Random Search
  3. Bayesian Optimization (Optuna)
  4. Meta-Harness (LLM Agent)  ← already implemented in main.py

All methods:
  - Same model (DistilBERT)
  - Same dataset (DAIR-AI Emotion)
  - Same search space
  - Same evaluation metric (Macro-F1 on held-out test set)
  - Same seed per trial for reproducibility

Output:
  - experiments/hpo_comparison/grid_search/
  - experiments/hpo_comparison/random_search/
  - experiments/hpo_comparison/bayesian/
  - experiments/hpo_comparison/comparison_report.csv
  - experiments/hpo_comparison/comparison_plot.png

Usage:
  python hpo_comparison.py                    # run all three baselines
  python hpo_comparison.py --method grid      # grid search only
  python hpo_comparison.py --method random    # random search only
  python hpo_comparison.py --method bayesian  # Optuna only
  python hpo_comparison.py --report           # generate report from saved results
"""

import argparse
import itertools
import json
import logging
import os
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from train import train_model
from utils import setup_logger, set_seed, save_json, load_json

logger = logging.getLogger("HPOComparison")


# ─────────────────────────────────────────────
# Search Space (identical for ALL methods)
# ─────────────────────────────────────────────

SEARCH_SPACE = {
    "learning_rate": [1e-5, 2e-5, 3e-5],
    "batch_size":    [8, 16, 32],
    "epochs":        [2, 3, 4],
    "loss":          ["cross_entropy", "focal_loss"],
    "class_weights": [False, True],
    "dropout":       [0.1, 0.2, 0.3],
}

# Reduced grid for faster experiments (comment out to use full space)
REDUCED_SEARCH_SPACE = {
    "learning_rate": [1e-5, 2e-5, 3e-5],
    "batch_size":    [16, 32],
    "epochs":        [2, 3],
    "loss":          ["cross_entropy", "focal_loss"],
    "class_weights": [False, True],
    "dropout":       [0.1, 0.2],
}

BASE_CFG = {
    "model_name":    "distilbert-base-uncased",
    "dataset_name":  "dair-ai/emotion",
    "num_labels":    6,
    "label_names":   ["sadness","joy","love","anger","fear","surprise"],
    "max_seq_length": 128,
    "warmup_ratio":  0.1,
    "weight_decay":  0.01,
    "optimizer":     "adamw",
    "scheduler":     "linear",
    "gradient_clip": 1.0,
    "fp16":          False,
    "augmentation":  "none",
    "seed":          42,
}


# ─────────────────────────────────────────────
# Single trial runner
# ─────────────────────────────────────────────

def run_trial(cfg: dict, trial_dir: str, trial_id: str) -> dict:
    """
    Run one training trial and return results dict.
    Returns None on failure.
    """
    os.makedirs(trial_dir, exist_ok=True)
    save_json(cfg, os.path.join(trial_dir, "config.json"))

    start = time.time()
    try:
        result = train_model(cfg, trial_dir)
        elapsed = time.time() - start

        metrics = result["test_metrics"]
        summary = {
            "trial_id":       trial_id,
            "learning_rate":  cfg["learning_rate"],
            "batch_size":     cfg["batch_size"],
            "epochs":         cfg["epochs"],
            "loss":           cfg["loss"],
            "class_weights":  cfg["class_weights"],
            "dropout":        cfg["dropout"],
            "accuracy":       metrics["accuracy"],
            "macro_f1":       metrics["macro_f1"],
            "per_class_f1":   metrics["per_class_f1"],
            "train_time_sec": elapsed,
            "success":        True,
        }
        save_json(summary, os.path.join(trial_dir, "results.json"))
        logger.info(
            f"  {trial_id} | lr={cfg['learning_rate']} batch={cfg['batch_size']} "
            f"epochs={cfg['epochs']} loss={cfg['loss']} | "
            f"macro_f1={metrics['macro_f1']:.4f} acc={metrics['accuracy']:.4f} | "
            f"time={elapsed:.0f}s"
        )
        return summary

    except Exception as e:
        elapsed = time.time() - start
        logger.error(f"  {trial_id} FAILED: {e}")
        summary = {
            "trial_id": trial_id,
            **{k: cfg.get(k) for k in REDUCED_SEARCH_SPACE},
            "accuracy": None, "macro_f1": None,
            "train_time_sec": elapsed, "success": False,
        }
        save_json(summary, os.path.join(trial_dir, "results.json"))
        return summary


# ─────────────────────────────────────────────
# 1. Grid Search
# ─────────────────────────────────────────────

def run_grid_search(base_dir: str, space: dict = None, max_trials: int = None) -> pd.DataFrame:
    """
    Exhaustive grid search over all combinations in the search space.
    """
    if space is None:
        space = REDUCED_SEARCH_SPACE

    keys   = list(space.keys())
    values = list(space.values())
    combos = list(itertools.product(*values))

    if max_trials:
        combos = combos[:max_trials]

    total = len(combos)
    logger.info(f"\nGrid Search: {total} combinations")
    logger.info("=" * 60)

    out_dir = os.path.join(base_dir, "grid_search")
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    results = []
    for i, combo in enumerate(combos, 1):
        cfg = dict(BASE_CFG)
        cfg.update(dict(zip(keys, combo)))

        trial_id  = f"grid_{i:03d}"
        trial_dir = os.path.join(out_dir, trial_id)

        logger.info(f"[{i}/{total}] {trial_id}")
        summary = run_trial(cfg, trial_dir, trial_id)
        summary["method"]        = "grid_search"
        summary["trial_number"]  = i
        summary["cumulative_best_f1"] = max(
            (r["macro_f1"] for r in results + [summary] if r.get("macro_f1")),
            default=0
        )
        results.append(summary)

        # Save running results
        pd.DataFrame(results).to_csv(
            os.path.join(out_dir, "grid_results.csv"), index=False
        )

    df = pd.DataFrame(results)
    logger.info(f"\nGrid Search best: {df['macro_f1'].max():.4f} macro-F1")
    return df


# ─────────────────────────────────────────────
# 2. Random Search
# ─────────────────────────────────────────────

def run_random_search(base_dir: str, n_trials: int = 20,
                      space: dict = None, seed: int = 42) -> pd.DataFrame:
    """
    Random sampling from the search space.
    n_trials should match the number of Meta-Harness experiments for fair comparison.
    """
    if space is None:
        space = REDUCED_SEARCH_SPACE

    rng = random.Random(seed)

    logger.info(f"\nRandom Search: {n_trials} trials")
    logger.info("=" * 60)

    out_dir = os.path.join(base_dir, "random_search")
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    results = []
    for i in range(1, n_trials + 1):
        cfg = dict(BASE_CFG)
        cfg["seed"] = seed + i  # different seed per trial
        for key, vals in space.items():
            cfg[key] = rng.choice(vals)

        trial_id  = f"random_{i:03d}"
        trial_dir = os.path.join(out_dir, trial_id)

        logger.info(f"[{i}/{n_trials}] {trial_id}")
        summary = run_trial(cfg, trial_dir, trial_id)
        summary["method"]       = "random_search"
        summary["trial_number"] = i
        summary["cumulative_best_f1"] = max(
            (r["macro_f1"] for r in results + [summary] if r.get("macro_f1")),
            default=0
        )
        results.append(summary)

        pd.DataFrame(results).to_csv(
            os.path.join(out_dir, "random_results.csv"), index=False
        )

    df = pd.DataFrame(results)
    logger.info(f"\nRandom Search best: {df['macro_f1'].max():.4f} macro-F1")
    return df


# ─────────────────────────────────────────────
# 3. Bayesian Optimization (Optuna)
# ─────────────────────────────────────────────

def run_bayesian_search(base_dir: str, n_trials: int = 20,
                        space: dict = None, seed: int = 42) -> pd.DataFrame:
    """
    Bayesian optimization using Optuna's TPE sampler.
    """
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        logger.error("Optuna not installed. Run: pip install optuna")
        return pd.DataFrame()

    if space is None:
        space = REDUCED_SEARCH_SPACE

    logger.info(f"\nBayesian Search (Optuna TPE): {n_trials} trials")
    logger.info("=" * 60)

    out_dir = os.path.join(base_dir, "bayesian")
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    results      = []
    trial_counter = [0]

    def objective(trial: "optuna.Trial") -> float:
        trial_counter[0] += 1
        i = trial_counter[0]

        cfg = dict(BASE_CFG)
        cfg["seed"] = seed + i

        # Suggest from search space
        cfg["learning_rate"] = trial.suggest_categorical(
            "learning_rate", space["learning_rate"])
        cfg["batch_size"]    = trial.suggest_categorical(
            "batch_size", space["batch_size"])
        cfg["epochs"]        = trial.suggest_categorical(
            "epochs", space["epochs"])
        cfg["loss"]          = trial.suggest_categorical(
            "loss", space["loss"])
        cfg["class_weights"] = trial.suggest_categorical(
            "class_weights", space["class_weights"])
        cfg["dropout"]       = trial.suggest_categorical(
            "dropout", space["dropout"])

        trial_id  = f"bayes_{i:03d}"
        trial_dir = os.path.join(out_dir, trial_id)

        logger.info(f"[{i}/{n_trials}] {trial_id}")
        summary = run_trial(cfg, trial_dir, trial_id)
        summary["method"]       = "bayesian"
        summary["trial_number"] = i
        summary["cumulative_best_f1"] = max(
            (r["macro_f1"] for r in results + [summary] if r.get("macro_f1")),
            default=0
        )
        results.append(summary)

        pd.DataFrame(results).to_csv(
            os.path.join(out_dir, "bayesian_results.csv"), index=False
        )

        f1 = summary.get("macro_f1")
        return f1 if f1 is not None else 0.0

    sampler = optuna.samplers.TPESampler(seed=seed)
    study   = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    df = pd.DataFrame(results)
    logger.info(f"\nBayesian Search best: {df['macro_f1'].max():.4f} macro-F1")

    # Save Optuna study summary
    optuna_summary = {
        "best_value":  study.best_value,
        "best_params": study.best_params,
        "n_trials":    len(study.trials),
    }
    save_json(optuna_summary, os.path.join(out_dir, "optuna_summary.json"))

    return df


# ─────────────────────────────────────────────
# Load Meta-Harness results
# ─────────────────────────────────────────────

def load_meta_harness_results(exp_base: str = "experiments") -> pd.DataFrame:
    """
    Load results from the Meta-Harness loop (experiments/exp_XXX/results.json).
    """
    rows = []
    exp_base_path = Path(exp_base)

    for exp_dir in sorted(exp_base_path.iterdir()):
        if not exp_dir.is_dir() or not exp_dir.name.startswith("exp_"):
            continue
        results_path = exp_dir / "results.json"
        if not results_path.exists():
            continue

        r = load_json(str(results_path))
        metrics = r.get("test_metrics", {})
        rows.append({
            "trial_id":       r.get("exp_id"),
            "method":         "meta_harness",
            "trial_number":   int(exp_dir.name.split("_")[1]),
            "learning_rate":  r.get("learning_rate"),
            "batch_size":     r.get("batch_size"),
            "epochs":         r.get("epochs"),
            "loss":           r.get("loss"),
            "class_weights":  r.get("class_weights"),
            "dropout":        r.get("dropout"),
            "accuracy":       metrics.get("accuracy"),
            "macro_f1":       metrics.get("macro_f1"),
            "train_time_sec": r.get("train_time_sec"),
            "success":        True,
        })

    if not rows:
        logger.warning("No Meta-Harness results found in experiments/")
        return pd.DataFrame()

    df = pd.DataFrame(rows).sort_values("trial_number").reset_index(drop=True)

    # Add cumulative best
    best = 0
    cum_best = []
    for f1 in df["macro_f1"]:
        if f1 and f1 > best:
            best = f1
        cum_best.append(best)
    df["cumulative_best_f1"] = cum_best

    return df


# ─────────────────────────────────────────────
# Comparison report + plot
# ─────────────────────────────────────────────

def generate_comparison_report(base_dir: str, exp_base: str = "experiments"):
    """
    Combine results from all methods and generate:
      - comparison_report.csv
      - comparison_plot.png  (convergence curves)
      - summary_table.csv
    """
    out_dir = os.path.join(base_dir)
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # ── Load each method ─────────────────────────────────────────────────
    dfs = {}
    method_dirs = {
        "grid_search":   os.path.join(base_dir, "grid_search",   "grid_results.csv"),
        "random_search": os.path.join(base_dir, "random_search", "random_results.csv"),
        "bayesian":      os.path.join(base_dir, "bayesian",      "bayesian_results.csv"),
    }
    for method, path in method_dirs.items():
        if os.path.exists(path):
            dfs[method] = pd.read_csv(path)
            logger.info(f"Loaded {method}: {len(dfs[method])} trials")

    meta_df = load_meta_harness_results(exp_base)
    if not meta_df.empty:
        dfs["meta_harness"] = meta_df

    if not dfs:
        logger.error("No results found for any method.")
        return

    # ── Summary table ─────────────────────────────────────────────────────
    summary_rows = []
    for method, df in dfs.items():
        valid = df[df["macro_f1"].notna()]
        if valid.empty:
            continue
        best_idx  = valid["macro_f1"].idxmax()
        best_row  = valid.loc[best_idx]
        n_trials  = len(df)
        # Trials needed to reach 95% of best performance
        target    = valid["macro_f1"].max() * 0.95
        cum_col   = "cumulative_best_f1"
        if cum_col in valid.columns:
            trials_to_95 = valid[valid[cum_col] >= target]["trial_number"].min()
        else:
            trials_to_95 = None

        summary_rows.append({
            "method":           method,
            "n_trials":         n_trials,
            "best_macro_f1":    round(valid["macro_f1"].max(), 4),
            "mean_macro_f1":    round(valid["macro_f1"].mean(), 4),
            "std_macro_f1":     round(valid["macro_f1"].std(), 4),
            "best_accuracy":    round(valid["accuracy"].max(), 4) if "accuracy" in valid else None,
            "trials_to_95pct":  trials_to_95,
            "total_time_min":   round(valid["train_time_sec"].sum() / 60, 1) if "train_time_sec" in valid else None,
            "best_lr":          best_row.get("learning_rate"),
            "best_batch":       best_row.get("batch_size"),
            "best_epochs":      best_row.get("epochs"),
            "best_loss":        best_row.get("loss"),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(out_dir, "summary_table.csv"), index=False)
    logger.info("\n" + "=" * 60)
    logger.info("COMPARISON SUMMARY")
    logger.info("=" * 60)
    logger.info("\n" + summary_df.to_string(index=False))

    # ── Combine all results ───────────────────────────────────────────────
    all_dfs = []
    for method, df in dfs.items():
        df = df.copy()
        df["method"] = method
        all_dfs.append(df)
    combined = pd.concat(all_dfs, ignore_index=True)
    combined.to_csv(os.path.join(out_dir, "comparison_report.csv"), index=False)

    # ── Plot ─────────────────────────────────────────────────────────────
    _plot_comparison(dfs, summary_df, out_dir)

    return summary_df


def _plot_comparison(dfs: dict, summary_df: pd.DataFrame, out_dir: str):
    """Generate a 2×2 comparison figure."""
    METHOD_COLORS = {
        "grid_search":   "#4C72B0",
        "random_search": "#DD8452",
        "bayesian":      "#55A868",
        "meta_harness":  "#C44E52",
    }
    METHOD_LABELS = {
        "grid_search":   "Grid Search",
        "random_search": "Random Search",
        "bayesian":      "Bayesian (Optuna)",
        "meta_harness":  "Meta-Harness (Ours)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("HPO Method Comparison — Emotion Classification (DistilBERT)",
                 fontsize=13, fontweight="bold", y=1.01)

    # ── Plot 1: Convergence curves (cumulative best F1 vs trial) ─────────
    ax = axes[0, 0]
    for method, df in dfs.items():
        valid = df[df["macro_f1"].notna()].copy()
        if "cumulative_best_f1" not in valid.columns:
            continue
        color = METHOD_COLORS.get(method, "gray")
        label = METHOD_LABELS.get(method, method)
        lw    = 3 if method == "meta_harness" else 1.5
        ax.plot(valid["trial_number"], valid["cumulative_best_f1"],
                color=color, label=label, linewidth=lw,
                marker="o", markersize=4)
    ax.set_xlabel("Trial Number")
    ax.set_ylabel("Best Macro-F1 (cumulative)")
    ax.set_title("Convergence Curve")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_ylim(0.7, 1.0)

    # ── Plot 2: Best Macro-F1 bar chart ──────────────────────────────────
    ax = axes[0, 1]
    if not summary_df.empty:
        methods = summary_df["method"].tolist()
        f1s     = summary_df["best_macro_f1"].tolist()
        stds    = summary_df["std_macro_f1"].tolist()
        colors  = [METHOD_COLORS.get(m, "gray") for m in methods]
        labels  = [METHOD_LABELS.get(m, m) for m in methods]
        bars    = ax.bar(labels, f1s, color=colors, alpha=0.85,
                         yerr=stds, capsize=4)
        for bar, f1 in zip(bars, f1s):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.003,
                    f"{f1:.4f}", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("Best Macro-F1")
        ax.set_title("Best Performance Achieved")
        ax.set_ylim(0.7, 1.0)
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.3)

    # ── Plot 3: Trials needed to reach 95% of best ───────────────────────
    ax = axes[1, 0]
    if not summary_df.empty and "trials_to_95pct" in summary_df.columns:
        valid_t = summary_df[summary_df["trials_to_95pct"].notna()]
        if not valid_t.empty:
            methods = valid_t["method"].tolist()
            trials  = valid_t["trials_to_95pct"].tolist()
            colors  = [METHOD_COLORS.get(m, "gray") for m in methods]
            labels  = [METHOD_LABELS.get(m, m) for m in methods]
            bars    = ax.bar(labels, trials, color=colors, alpha=0.85)
            for bar, t in zip(bars, trials):
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.1,
                        str(int(t)), ha="center", va="bottom", fontsize=10)
            ax.set_ylabel("Number of Trials")
            ax.set_title("Trials Needed to Reach 95% of Best F1\n(lower = more efficient)")
            ax.tick_params(axis="x", rotation=15)
            ax.grid(axis="y", alpha=0.3)

    # ── Plot 4: All trials scatter (trial# vs macro_f1) ──────────────────
    ax = axes[1, 1]
    for method, df in dfs.items():
        valid = df[df["macro_f1"].notna()]
        color = METHOD_COLORS.get(method, "gray")
        label = METHOD_LABELS.get(method, method)
        size  = 60 if method == "meta_harness" else 30
        alpha = 0.9 if method == "meta_harness" else 0.5
        ax.scatter(valid["trial_number"], valid["macro_f1"],
                   color=color, label=label, s=size, alpha=alpha,
                   zorder=3 if method == "meta_harness" else 2)
    ax.set_xlabel("Trial Number")
    ax.set_ylabel("Macro-F1")
    ax.set_title("All Trials — Individual Run Performance")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(out_dir, "comparison_plot.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"\nComparison plot saved → {plot_path}")


# ─────────────────────────────────────────────
# Efficiency analysis (for paper table)
# ─────────────────────────────────────────────

def print_paper_table(summary_df: pd.DataFrame):
    """
    Print a LaTeX-ready table for the paper.
    """
    METHOD_LABELS = {
        "grid_search":   "Grid Search",
        "random_search": "Random Search",
        "bayesian":      "Bayesian Opt. (Optuna)",
        "meta_harness":  "\\textbf{Meta-Harness (Ours)}",
    }

    print("\n" + "=" * 70)
    print("PAPER TABLE (LaTeX format)")
    print("=" * 70)
    print("\\begin{table}[h]")
    print("\\centering")
    print("\\begin{tabular}{lcccc}")
    print("\\hline")
    print("Method & Trials & Best F1 & Mean F1±Std & Trials to 95\\% \\\\")
    print("\\hline")

    for _, row in summary_df.iterrows():
        method = METHOD_LABELS.get(row["method"], row["method"])
        trials_to_95 = int(row["trials_to_95pct"]) if pd.notna(row.get("trials_to_95pct")) else "—"
        print(
            f"{method} & {int(row['n_trials'])} & "
            f"{row['best_macro_f1']:.4f} & "
            f"{row['mean_macro_f1']:.4f}$\\pm${row['std_macro_f1']:.4f} & "
            f"{trials_to_95} \\\\"
        )

    print("\\hline")
    print("\\end{tabular}")
    print("\\caption{Comparison of HPO methods on DAIR-AI Emotion (DistilBERT-base-uncased)}")
    print("\\label{tab:hpo_comparison}")
    print("\\end{table}")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="HPO Comparison Framework")
    p.add_argument("--method",    default="all",
                   choices=["all", "grid", "random", "bayesian", "report"],
                   help="Which method to run")
    p.add_argument("--trials",    type=int, default=20,
                   help="Number of trials for random/bayesian (default: 20)")
    p.add_argument("--seeds",     type=int, nargs="+", default=[42],
                   help="Seeds to run each trial with (default: [42]). "
                        "Multiple seeds enable statistical significance tests. "
                        "Example: --seeds 42 123 456")
    p.add_argument("--base-dir",  default="experiments/hpo_comparison",
                   help="Base directory for HPO comparison results")
    p.add_argument("--exp-base",  default="experiments",
                   help="Base directory with Meta-Harness results")
    p.add_argument("--report",    action="store_true",
                   help="Generate report only (no training)")
    p.add_argument("--latex",     action="store_true",
                   help="Print LaTeX table for paper")
    return p.parse_args()


if __name__ == "__main__":
    args   = parse_args()
    logger = setup_logger(
        "HPOComparison",
        log_file=os.path.join(args.base_dir, "hpo_comparison.log")
    )
    Path(args.base_dir).mkdir(parents=True, exist_ok=True)

    if args.report or args.method == "report":
        summary = generate_comparison_report(args.base_dir, args.exp_base)
        if args.latex and summary is not None:
            print_paper_table(summary)

    else:
        run_methods = (
            ["grid", "random", "bayesian"] if args.method == "all"
            else [args.method]
        )

        for method in run_methods:
            if method == "grid":
                df = run_grid_search(args.base_dir)
            elif method == "random":
                df = run_random_search(args.base_dir, n_trials=args.trials)
            elif method == "bayesian":
                df = run_bayesian_search(args.base_dir, n_trials=args.trials)

        # Auto-generate report after all runs
        logger.info("\nGenerating comparison report …")
        summary = generate_comparison_report(args.base_dir, args.exp_base)
        if summary is not None:
            print_paper_table(summary)
