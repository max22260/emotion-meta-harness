"""
llm_agent.py — LLM-driven hyperparameter optimization agent.

Supports:
  - Anthropic Claude API  (backend: "anthropic")
  - OpenAI API            (backend: "openai")
  - Ollama local models   (backend: "ollama")
  - Heuristic fallback    (backend: "heuristic") — no API key required

The agent receives experiment results and returns ONLY a JSON dict
of suggested hyperparameter improvements.
"""

import json
import logging
import os
import re
import requests

import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Rich context loaders
# ─────────────────────────────────────────────

def _load_misclassified(exp_dir: str, n: int = 20) -> str:
    """Load top-N misclassified samples from CSV."""
    path = os.path.join(exp_dir, "misclassified_samples.csv")
    if not exp_dir or not os.path.exists(path):
        return "Not available."
    try:
        df = pd.read_csv(path)
        if df.empty:
            return "No misclassified samples (perfect test accuracy!)."

        # Show confusion breakdown first
        breakdown = (
            df.groupby(["true_label", "predicted_label"])
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
            .head(10)
        )
        breakdown_str = breakdown.to_string(index=False)

        # Then sample examples
        sample = df[["text", "true_label", "predicted_label"]].head(n).to_string(index=False)
        return f"### Confusion breakdown (true → predicted):\n{breakdown_str}\n\n### Sample misclassified texts:\n{sample}"
    except Exception as e:
        return f"Could not load misclassified samples: {e}"


def _load_classification_report(exp_dir: str) -> str:
    """Load the full classification report text."""
    path = os.path.join(exp_dir, "classification_report.txt")
    if not exp_dir or not os.path.exists(path):
        return "Not available."
    try:
        with open(path, "r") as f:
            return f.read()
    except Exception as e:
        return f"Could not load classification report: {e}"


def _load_training_curves(results: dict) -> str:
    """Format training history as a readable table."""
    history = results.get("history", {})
    if not history or not history.get("train_loss"):
        return "Not available."

    train_loss = history.get("train_loss", [])
    val_loss   = history.get("val_loss", [])
    val_acc    = history.get("val_acc", [])
    val_f1     = history.get("val_f1", [])

    lines = ["epoch | train_loss | val_loss | val_acc | val_f1"]
    lines.append("-" * 55)
    for i, tl in enumerate(train_loss):
        vl  = val_loss[i]  if i < len(val_loss) else "—"
        va  = val_acc[i]   if i < len(val_acc)  else "—"
        vf  = val_f1[i]    if i < len(val_f1)   else "—"
        vl_s  = f"{vl:.4f}"  if isinstance(vl, float)  else str(vl)
        va_s  = f"{va:.4f}"  if isinstance(va, float)   else str(va)
        vf_s  = f"{vf:.4f}"  if isinstance(vf, float)   else str(vf)
        lines.append(f"  {i+1:3d}  |  {tl:.4f}    | {vl_s}   | {va_s}  | {vf_s}")

    # Detect trends
    trends = []
    if len(val_f1) >= 2:
        if val_f1[-1] < val_f1[-2]:
            trends.append("⚠ Val F1 dropped in last epoch — possible overfitting.")
        if val_f1[-1] > val_f1[0]:
            trends.append("✓ Val F1 improved over training.")
    if len(train_loss) >= 2 and train_loss[-1] > train_loss[-2]:
        trends.append("⚠ Train loss increased in last epoch — unstable training.")

    result = "\n".join(lines)
    if trends:
        result += "\n\nTrend observations:\n" + "\n".join(trends)
    return result


def _load_recent_logs(exp_dir: str, exp_base: str, n_lines: int = 40) -> str:
    """Load last N lines from the meta_loop.log file."""
    log_path = os.path.join(exp_base, "meta_loop.log") if exp_base else None
    if not log_path or not os.path.exists(log_path):
        return "Not available."
    try:
        with open(log_path, "r") as f:
            lines = f.readlines()
        tail = lines[-n_lines:]
        return "".join(tail)
    except Exception as e:
        return f"Could not load logs: {e}"


# ─────────────────────────────────────────────
# Prompt builder
# ─────────────────────────────────────────────

def build_analysis_prompt(
    results: dict,
    cfg: dict,
    history: list,
    exp_dir: str = "",
    exp_base: str = "",
) -> str:
    """
    Build a richly-contextualised prompt that sends the LLM everything:
      - current config
      - test metrics + per-class F1
      - full classification report
      - epoch-by-epoch training curves
      - misclassified samples with confusion breakdown
      - last 40 lines of training logs
      - last 3 experiment history for trend analysis
    """
    per_class_f1  = results.get("test_metrics", {}).get("per_class_f1", {})
    worst_classes = sorted(per_class_f1.items(), key=lambda x: x[1])[:3]
    best_classes  = sorted(per_class_f1.items(), key=lambda x: x[1], reverse=True)[:3]

    # ── History summary ───────────────────────────────────────────────────
    history_summary = ""
    if history:
        history_summary = "\n## Previous experiments (last 3):\n"
        for i, h in enumerate(history[-3:], 1):
            h_metrics = h.get("test_metrics", {})
            mf1 = h_metrics.get("macro_f1", 0)
            acc = h_metrics.get("accuracy", 0)
            history_summary += (
                f"  Run {i}: lr={h.get('learning_rate')}, "
                f"batch={h.get('batch_size')}, "
                f"epochs={h.get('epochs')}, "
                f"loss={h.get('loss')}, "
                f"aug={h.get('augmentation')}, "
                f"class_weights={h.get('class_weights')}, "
                f"dropout={h.get('dropout')}, "
                f"macro_f1={mf1:.4f}, acc={acc:.4f}\n"
            )
        # Trend arrow
        if len(history) >= 2:
            prev_f1 = history[-2].get("test_metrics", {}).get("macro_f1", 0)
            curr_f1 = results.get("test_metrics", {}).get("macro_f1", 0)
            delta   = curr_f1 - prev_f1
            arrow   = "↑" if delta > 0 else "↓" if delta < 0 else "→"
            history_summary += f"\n  Macro-F1 trend vs previous run: {arrow} {delta:+.4f}\n"

    # ── Load all artefacts ────────────────────────────────────────────────
    classification_report = _load_classification_report(exp_dir)
    training_curves       = _load_training_curves(results)
    misclassified         = _load_misclassified(exp_dir, n=20)
    recent_logs           = _load_recent_logs(exp_dir, exp_base, n_lines=40)

    prompt = f"""You are a senior machine learning research engineer specializing in NLP and emotion classification.

Your job is to analyze a complete experiment report and suggest the BEST possible hyperparameter changes for the next training run.

You have access to ALL experiment artefacts below. Study them carefully before deciding.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## 1. CURRENT CONFIGURATION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- model:                        {cfg.get('model_name')}
- learning_rate:                {cfg.get('learning_rate')}
- batch_size:                   {cfg.get('batch_size')}
- epochs:                       {cfg.get('epochs')}
- loss:                         {cfg.get('loss')}
- label_smoothing:              {cfg.get('label_smoothing', 0.0)}
- class_weights:                {cfg.get('class_weights')}
- augmentation:                 {cfg.get('augmentation')}
- optimizer:                    {cfg.get('optimizer')}
- scheduler:                    {cfg.get('scheduler')}
- dropout:                      {cfg.get('dropout')}
- classifier_dropout:           {cfg.get('classifier_dropout', 0.1)}
- warmup_ratio:                 {cfg.get('warmup_ratio')}
- gradient_accumulation_steps: {cfg.get('gradient_accumulation_steps', 1)}
- layerwise_lr_decay:           {cfg.get('layerwise_lr_decay', 1.0)}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## 2. TEST SET RESULTS SUMMARY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- accuracy:       {results.get('test_metrics', {}).get('accuracy', 0):.4f}
- macro_f1:       {results.get('test_metrics', {}).get('macro_f1', 0):.4f}
- best_val_f1:    {results.get('best_val_f1', 0):.4f}
- val/test gap:   {results.get('best_val_f1', 0) - results.get('test_metrics', {}).get('macro_f1', 0):.4f}
- train_time_sec: {results.get('train_time_sec', 0):.1f}

Per-class F1:
{json.dumps(per_class_f1, indent=2)}

Worst 3 classes: {[c for c, _ in worst_classes]} → scores: {[round(s,4) for _,s in worst_classes]}
Best  3 classes: {[c for c, _ in best_classes]}  → scores: {[round(s,4) for _,s in best_classes]}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## 3. FULL CLASSIFICATION REPORT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{classification_report}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## 4. EPOCH-BY-EPOCH TRAINING CURVES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{training_curves}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## 5. MISCLASSIFIED SAMPLES + CONFUSION BREAKDOWN
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{misclassified}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## 6. RECENT TRAINING LOGS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{recent_logs}
{history_summary}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
## 7. YOUR ANALYSIS TASK
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Using ALL the information above:

1. Identify the root cause of poor performance (e.g. which class pairs are confused, overfitting signals in curves, log warnings)
2. Look at the misclassified examples — what linguistic patterns is the model missing?
3. Check training curves for underfitting / overfitting / instability
4. Consider the history trend — what already failed, what helped?
5. Suggest the SINGLE best set of changes for the next run

## STRICT OUTPUT REQUIREMENT:
Return ONLY a valid JSON object with exactly TWO top-level keys: "reasoning" and "config".
NO explanation outside the JSON. NO preamble. NO markdown fences.

Structure:
{{
  "reasoning": {{
    "problem_identified": "One sentence: what is the main weakness you identified and why.",
    "evidence": "One sentence: which specific metric, curve, or misclassified example supports this.",
    "decision": "One sentence: what you are changing and why it addresses the problem.",
    "expected_outcome": "One sentence: what improvement you expect in the next run."
  }},
  "config": {{
    "learning_rate":               <float: 1e-6 to 1e-3>,
    "batch_size":                  <int: 4 | 8 | 16 | 32 | 64>,
    "epochs":                      <int: 1 to 10>,
    "loss":                        <"cross_entropy" | "focal_loss" | "label_smoothing">,
    "label_smoothing":             <float: 0.0 to 0.3 — only used when loss=label_smoothing>,
    "class_weights":               <true | false>,
    "augmentation":                <"none" | "synonym_replace" | "eda">,
    "optimizer":                   <"adamw" | "adam">,
    "scheduler":                   <"linear" | "cosine">,
    "dropout":                     <float: 0.0 to 0.5 — backbone dropout>,
    "classifier_dropout":          <float: 0.0 to 0.5 — classification head dropout only>,
    "warmup_ratio":                <float: 0.0 to 0.3>,
    "gradient_accumulation_steps": <int: 1 to 8 — effective_batch = batch x steps>,
    "layerwise_lr_decay":          <float: 0.8 to 1.0 — 1.0=off, 0.9=strong decay>
  }}
}}

Rules:
- "reasoning" must always be present — this is the scientific justification for your decisions.
- "config" must contain ONLY the keys you want to change (omit unchanged keys).
- All reasoning must be in English.
- Return ONLY the JSON object. Nothing else."""

    return prompt


# ─────────────────────────────────────────────
# JSON extraction helper
# ─────────────────────────────────────────────

def extract_json(text: str) -> tuple:
    """
    Extract and parse the LLM response which must follow the structure:
    {
      "reasoning": { "problem_identified": ..., "evidence": ...,
                     "decision": ..., "expected_outcome": ... },
      "config":    { <hyperparameter key>: <value>, ... }
    }

    Returns:
        (reasoning_dict, config_dict)
        reasoning_dict: the full reasoning block
        config_dict:    only the hyperparameter suggestions

    Falls back gracefully if the LLM returns a flat config dict (old format).
    """
    # Strip markdown fences
    text = re.sub(r"```(?:json)?", "", text).strip()
    text = re.sub(r"```", "", text).strip()

    # Find the outermost { ... } block
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError(f"No JSON object found in LLM response.\nRaw: {text[:500]}")

    try:
        parsed = json.loads(match.group())
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON from LLM: {e}\nRaw: {text[:500]}")

    # ── New format: {reasoning: {...}, config: {...}} ─────────────────────
    if "reasoning" in parsed and "config" in parsed:
        reasoning = parsed["reasoning"]
        config    = parsed["config"]
        return reasoning, config

    # ── Fallback: flat config dict (old format) ───────────────────────────
    logger.warning(
        "LLM returned flat config dict instead of {reasoning, config} format. "
        "Reasoning will be empty. Consider updating the prompt."
    )
    return {}, parsed


# ─────────────────────────────────────────────
# LLM interaction logger
# ─────────────────────────────────────────────

def _log_llm_interaction(
    exp_dir: str,
    exp_id: str,
    backend: str,
    model: str,
    prompt: str,
    raw_response: str,
    reasoning: dict,
    config: dict,
    success: bool,
    error: str = "",
):
    """
    Save a full record of every LLM request + response to:
      - experiments/exp_XXX/llm_interaction.json   (structured)
      - experiments/llm_interactions.log           (human-readable append log)

    The reasoning field contains the LLM scientific justification — this is
    the key contribution for the paper (explainable HPO).
    """
    import datetime
    record = {
        "timestamp":    datetime.datetime.now().isoformat(),
        "exp_id":       exp_id,
        "backend":      backend,
        "model":        model,
        "success":      success,
        "error":        error,
        "prompt_chars": len(prompt),
        "prompt":       prompt,
        "raw_response": raw_response,
        "reasoning":    reasoning,
        "config":       config,
    }

    # ── Per-experiment JSON ───────────────────────────────────────────────
    if exp_dir:
        interaction_path = os.path.join(exp_dir, "llm_interaction.json")
        try:
            os.makedirs(exp_dir, exist_ok=True)
            with open(interaction_path, "w", encoding="utf-8") as f:
                json.dump(record, f, indent=2, default=str)
        except Exception as e:
            logger.warning(f"Could not save llm_interaction.json: {e}")

    # ── Append to master interaction log ─────────────────────────────────
    exp_base = os.path.dirname(exp_dir) if exp_dir else "experiments"
    master_log = os.path.join(exp_base, "llm_interactions.log")
    try:
        sep  = "=" * 72
        dash = "-" * 72
        with open(master_log, "a", encoding="utf-8") as f:
            f.write(f"\n{sep}\n")
            f.write(f"TIMESTAMP : {record['timestamp']}\n")
            f.write(f"EXP       : {exp_id}\n")
            f.write(f"BACKEND   : {backend} / {model}\n")
            f.write(f"SUCCESS   : {success}\n")
            if error:
                f.write(f"ERROR     : {error}\n")

            # ── Reasoning block (the paper contribution) ──────────────────
            f.write(f"\n{dash}\n")
            f.write("LLM SCIENTIFIC REASONING:\n")
            f.write(f"{dash}\n")
            if reasoning:
                f.write(f"  Problem   : {reasoning.get('problem_identified', '—')}\n")
                f.write(f"  Evidence  : {reasoning.get('evidence', '—')}\n")
                f.write(f"  Decision  : {reasoning.get('decision', '—')}\n")
                f.write(f"  Expected  : {reasoning.get('expected_outcome', '—')}\n")
            else:
                f.write("  (No reasoning provided — flat config format)\n")

            # ── Config changes ────────────────────────────────────────────
            f.write(f"\n{dash}\n")
            f.write("SUGGESTED CONFIG CHANGES:\n")
            f.write(json.dumps(config, indent=2, default=str) + "\n")

            # ── Full prompt and raw response ──────────────────────────────
            f.write(f"\n{dash}\n")
            f.write(f"PROMPT ({len(prompt)} chars):\n")
            f.write(prompt)
            f.write(f"\n{dash}\n")
            f.write("RAW RESPONSE:\n")
            f.write(raw_response if raw_response else "(empty)")
            f.write(f"\n{sep}\n")
    except Exception as e:
        logger.warning(f"Could not append to llm_interactions.log: {e}")

    # ── Console summary with reasoning ───────────────────────────────────
    status = "✓ SUCCESS" if success else f"✗ FAILED ({error[:80]})"
    logger.info(
        f"LLM interaction logged | {backend}/{model} | "
        f"prompt={len(prompt)}c | response={len(raw_response)}c | {status}"
    )
    if reasoning and success:
        logger.info(f"  └─ Problem  : {reasoning.get('problem_identified', '—')}")
        logger.info(f"  └─ Decision : {reasoning.get('decision', '—')}")
        logger.info(f"  └─ Expected : {reasoning.get('expected_outcome', '—')}")


# ─────────────────────────────────────────────
# Backend implementations
# ─────────────────────────────────────────────

def _call_anthropic(prompt: str, model: str) -> str:
    """
    Call Anthropic Claude API with deterministic settings for reproducibility.
    temperature=0 minimizes randomness for paper experiments.
    """
    try:
        import anthropic
        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
        message = client.messages.create(
            model=model,
            max_tokens=2048,
            temperature=0.0,  # deterministic for reproducibility
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text
    except ImportError:
        raise ImportError("anthropic package not installed. Run: pip install anthropic")


def _call_openai(prompt: str, model: str = "gpt-4o-mini") -> str:
    """Call OpenAI API."""
    try:
        import openai
        client = openai.OpenAI()  # reads OPENAI_API_KEY from env
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are an ML research assistant. Return ONLY valid JSON."},
                {"role": "user",   "content": prompt},
            ],
            max_tokens=512,
            temperature=0.2,
        )
        return response.choices[0].message.content
    except ImportError:
        raise ImportError("openai package not installed. Run: pip install openai")


def _call_ollama(prompt: str, model: str = "qwen2.5:7b") -> str:
    """Call local Ollama server."""
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": 512},
    }
    try:
        resp = requests.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json().get("response", "")
    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            "Ollama server not reachable at localhost:11434. "
            "Start it with: ollama serve"
        )


def _heuristic_agent(results: dict, cfg: dict, history: list) -> dict:
    """
    Rule-based fallback agent. No API needed.
    Applies simple heuristics based on the observed metrics.
    """
    suggestions = {}
    macro_f1    = results.get("test_metrics", {}).get("macro_f1", 0)
    per_class   = results.get("test_metrics", {}).get("per_class_f1", {})
    accuracy    = results.get("test_metrics", {}).get("accuracy", 0)

    # Detect class imbalance (large spread in per-class F1)
    f1_vals = list(per_class.values())
    if f1_vals:
        f1_spread = max(f1_vals) - min(f1_vals)
        if f1_spread > 0.2:
            logger.info("Heuristic: high F1 spread → enabling class weights + focal loss")
            suggestions["class_weights"] = True
            suggestions["loss"] = "focal_loss"
        elif f1_spread > 0.1:
            logger.info("Heuristic: moderate F1 spread → enabling class weights")
            suggestions["class_weights"] = True

    # Underfitting: low macro F1
    if macro_f1 < 0.60:
        logger.info("Heuristic: low macro-F1 → reducing LR, adding augmentation")
        current_lr = float(cfg.get("learning_rate", 2e-5))
        suggestions["learning_rate"] = round(current_lr * 0.5, 8)
        suggestions["augmentation"] = "synonym_replace"
        suggestions["epochs"] = min(int(cfg.get("epochs", 3)) + 1, 6)

    # Overfitting: val >> test gap (approximated by val_f1 vs test_f1)
    best_val = results.get("best_val_f1", 0)
    if best_val - macro_f1 > 0.05:
        logger.info("Heuristic: val/test gap → increasing dropout, weight decay")
        suggestions["dropout"] = min(float(cfg.get("dropout", 0.1)) + 0.05, 0.4)
        suggestions["weight_decay"] = 0.05

    # Good performance: minor LR tweak
    if macro_f1 > 0.80:
        logger.info("Heuristic: strong performance → small LR reduction for fine-tuning")
        current_lr = float(cfg.get("learning_rate", 2e-5))
        suggestions["learning_rate"] = round(current_lr * 0.8, 8)
        suggestions["scheduler"] = "cosine"

    # Alternate between schedulers
    if not suggestions:
        current_sched = cfg.get("scheduler", "linear")
        suggestions["scheduler"] = "cosine" if current_sched == "linear" else "linear"

    logger.info(f"Heuristic suggestions: {suggestions}")
    return suggestions


# ─────────────────────────────────────────────
# Main agent entry point
# ─────────────────────────────────────────────

def analyze_and_suggest(
    results: dict,
    cfg: dict,
    history: list = None,
    exp_dir: str = "",
    exp_base: str = "",
) -> dict:
    """
    Core agent function: analyze results and return suggested config updates.

    Args:
        results:  The results.json dict for the latest experiment.
        cfg:      The current config.json dict.
        history:  List of previous results dicts (for trend awareness).
        exp_dir:  Path to the current experiment folder (for artefact loading).
        exp_base: Path to the experiments base folder (for log loading).

    Returns:
        A dict of config keys to update (validated by utils.validate_llm_config).
    """
    if history is None:
        history = []

    backend   = cfg.get("llm_backend", "heuristic").lower()
    llm_model = cfg.get("llm_model", "claude-sonnet-4-20250514")

    logger.info(f"LLM Agent — backend: {backend}, model: {llm_model}")

    # ── Heuristic path (no API) ───────────────────────────────────────────
    if backend == "heuristic":
        return _heuristic_agent(results, cfg, history)

    # ── Build rich prompt ─────────────────────────────────────────────────
    prompt = build_analysis_prompt(results, cfg, history, exp_dir, exp_base)
    logger.info(f"Prompt length: {len(prompt)} chars — sending to {backend} …")

    # ── Derive exp_id for logging ────────────────────────────────────────
    exp_id = os.path.basename(exp_dir) if exp_dir else "unknown"

    # ── Call LLM ─────────────────────────────────────────────────────────
    raw_response = ""
    try:
        if backend == "anthropic":
            raw_response = _call_anthropic(prompt, llm_model)
        elif backend == "openai":
            raw_response = _call_openai(prompt, llm_model)
        elif backend == "ollama":
            raw_response = _call_ollama(prompt, llm_model)
        else:
            logger.warning(f"Unknown backend '{backend}', falling back to heuristic.")
            return _heuristic_agent(results, cfg, history)

        reasoning, config_suggestions = extract_json(raw_response)

        # ── Log successful interaction with full reasoning ─────────────────
        _log_llm_interaction(
            exp_dir=exp_dir,
            exp_id=exp_id,
            backend=backend,
            model=llm_model,
            prompt=prompt,
            raw_response=raw_response,
            reasoning=reasoning,
            config=config_suggestions,
            success=True,
        )

        logger.info(f"LLM config suggestions: {config_suggestions}")
        return config_suggestions

    except (ValueError, ConnectionError, ImportError, Exception) as e:
        err_str = str(e)

        # ── Log failed interaction ────────────────────────────────────────
        _log_llm_interaction(
            exp_dir=exp_dir,
            exp_id=exp_id,
            backend=backend,
            model=llm_model,
            prompt=prompt,
            raw_response=raw_response,
            reasoning={},
            config={},
            success=False,
            error=err_str,
        )

        logger.warning(f"LLM agent failed ({err_str}). Falling back to heuristic agent.")
        return _heuristic_agent(results, cfg, history)


# ─────────────────────────────────────────────
# Standalone test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Minimal smoke test with heuristic backend
    dummy_results = {
        "test_metrics": {
            "accuracy": 0.72,
            "macro_f1": 0.65,
            "per_class_f1": {
                "sadness": 0.80, "joy": 0.85, "love": 0.45,
                "anger": 0.70, "fear": 0.55, "surprise": 0.50,
            }
        },
        "best_val_f1": 0.68,
        "train_time_sec": 120,
    }
    dummy_cfg = {
        "model_name": "distilbert-base-uncased",
        "learning_rate": 2e-5,
        "batch_size": 16,
        "epochs": 3,
        "loss": "cross_entropy",
        "class_weights": False,
        "augmentation": "none",
        "optimizer": "adamw",
        "scheduler": "linear",
        "dropout": 0.1,
        "llm_backend": "heuristic",
    }
    suggestions = analyze_and_suggest(dummy_results, dummy_cfg)
    print("Suggestions:", json.dumps(suggestions, indent=2))
