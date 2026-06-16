"""
llm_data_engine.py — LLM-driven Data Augmentation and Label Verification

This is the core innovation that transforms MetaHarness from a pure HPO tool
into a complete training optimizer. The LLM controls:

  1. Targeted Data Augmentation
     The LLM generates linguistically diverse new training samples
     for the worst-performing classes — not random synonym replacement.

  2. Label Quality Verification
     The LLM reviews misclassified samples and identifies noisy labels
     in the training data (joy/love ambiguity, etc).

  3. Confusion-Aware Sample Generation
     For each confused class pair (e.g. love vs joy), the LLM generates
     disambiguating examples that make the boundary clearer.

This module is called by the meta-loop BEFORE training, conditioned on the
previous experiment results — closing the loop between evaluation and data.
"""

import json
import logging
import os
import re
import time
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Targeted Data Augmentation
# ─────────────────────────────────────────────

AUGMENT_PROMPT_TEMPLATE = """You are a linguist generating training data for emotion classification.

## Task
Generate {n_samples} diverse English sentences that clearly express the emotion: **{emotion}**

## Requirements
1. Each sentence must be 5-25 words long.
2. Use varied vocabulary — do NOT repeat the same sentence pattern.
3. Mix sentence structures: declarative, exclamatory, fragments, questions.
4. Match the style of social media posts (informal, sometimes ungrammatical).
5. The emotion must be UNAMBIGUOUS — no overlap with other emotions.
6. Do NOT use the exact phrases from these existing samples:
{existing_samples}

## Context — Why we need new samples
The current model struggles with the "{emotion}" class:
- Current F1 score: {current_f1:.3f}
- Most often confused with: {confusion_target}
- Training samples available: {n_existing}

Focus on generating sentences that would NOT be confused with "{confusion_target}".

## STRICT OUTPUT FORMAT
Return ONLY a JSON array of strings. No preamble, no markdown fences, no explanation.

Example format:
["sentence one here", "another sentence", "third example", ...]

Generate exactly {n_samples} sentences now:"""


def generate_augmentation_samples(
    emotion: str,
    n_samples: int,
    current_f1: float,
    confusion_target: str,
    existing_samples: list,
    backend: str = "anthropic",
    model: str = "claude-sonnet-4-5",
    n_existing: int = 0,
) -> list:
    """
    Ask the LLM to generate new labeled samples for a specific emotion class.

    Returns a list of strings (the new sentences), or [] on failure.
    """
    # Show a few existing samples so the LLM avoids duplicating them
    sample_preview = "\n".join(
        f'  - "{s[:120]}"' for s in existing_samples[:5]
    )

    prompt = AUGMENT_PROMPT_TEMPLATE.format(
        n_samples=n_samples,
        emotion=emotion,
        current_f1=current_f1,
        confusion_target=confusion_target,
        existing_samples=sample_preview,
        n_existing=n_existing,
    )

    logger.info(
        f"Generating {n_samples} new '{emotion}' samples "
        f"(current F1={current_f1:.3f}, confused with {confusion_target})"
    )

    try:
        from llm_agent import _call_anthropic, _call_openai, _call_ollama

        if backend == "anthropic":
            raw = _call_anthropic(prompt, model)
        elif backend == "openai":
            raw = _call_openai(prompt, model)
        elif backend == "ollama":
            raw = _call_ollama(prompt, model)
        else:
            logger.warning(f"Unknown backend {backend} — skipping augmentation")
            return []

        # Parse JSON array
        raw = re.sub(r"```(?:json)?", "", raw).strip()
        raw = re.sub(r"```", "", raw).strip()
        match = re.search(r"\[[\s\S]*\]", raw)
        if not match:
            logger.warning("LLM did not return a valid JSON array")
            return []

        sentences = json.loads(match.group())
        # Sanity-check: must be list of strings, 3-50 words each
        clean = [
            s.strip() for s in sentences
            if isinstance(s, str) and 3 <= len(s.split()) <= 50
        ]
        logger.info(f"✓ Generated {len(clean)} valid samples for '{emotion}'")
        return clean

    except Exception as e:
        logger.warning(f"Augmentation generation failed for '{emotion}': {e}")
        return []


# ─────────────────────────────────────────────
# Label Quality Verification
# ─────────────────────────────────────────────

LABEL_VERIFY_PROMPT_TEMPLATE = """You are a careful annotator reviewing potentially mislabeled emotion data.

## Task
For each sentence below, judge whether its emotion label is correct.

Possible labels: sadness, joy, love, anger, fear, surprise

For each sample, respond with one of:
- "correct"     — the label is accurate
- "wrong:X"     — the label is wrong, should be X (e.g. "wrong:love")
- "ambiguous"   — the sentence could express multiple emotions

## Samples
{samples}

## STRICT OUTPUT FORMAT
Return ONLY a JSON array, one entry per sample, in order.
Each entry: {{"id": <int>, "verdict": "correct"|"wrong:X"|"ambiguous", "reason": "<1 short sentence>"}}

No preamble, no markdown. Return the JSON array directly."""


def verify_labels(
    misclassified_df: pd.DataFrame,
    n_to_check: int = 30,
    backend: str = "anthropic",
    model: str = "claude-sonnet-4-5",
) -> pd.DataFrame:
    """
    Ask the LLM to verify the labels of misclassified samples.
    Returns a DataFrame with verdict + reason columns added.
    """
    if misclassified_df.empty:
        return misclassified_df.copy()

    sample_df = misclassified_df.head(n_to_check).copy().reset_index(drop=True)

    # Format samples for the prompt
    sample_text = "\n".join(
        f'{i}. "{row["text"][:200]}" — labeled as "{row["true_label"]}"'
        for i, row in sample_df.iterrows()
    )

    prompt = LABEL_VERIFY_PROMPT_TEMPLATE.format(samples=sample_text)

    logger.info(f"Verifying {len(sample_df)} potentially noisy labels …")

    try:
        from llm_agent import _call_anthropic, _call_openai, _call_ollama

        if backend == "anthropic":
            raw = _call_anthropic(prompt, model)
        elif backend == "openai":
            raw = _call_openai(prompt, model)
        elif backend == "ollama":
            raw = _call_ollama(prompt, model)
        else:
            return sample_df

        # Parse
        raw = re.sub(r"```(?:json)?", "", raw).strip()
        raw = re.sub(r"```", "", raw).strip()
        match = re.search(r"\[[\s\S]*\]", raw)
        if not match:
            logger.warning("Label verification: no JSON array found")
            return sample_df

        verdicts = json.loads(match.group())

        # Merge verdicts back into the DataFrame
        verdict_map = {v["id"]: v for v in verdicts if "id" in v}
        sample_df["verdict"] = sample_df.index.map(
            lambda i: verdict_map.get(i, {}).get("verdict", "unchecked")
        )
        sample_df["verdict_reason"] = sample_df.index.map(
            lambda i: verdict_map.get(i, {}).get("reason", "")
        )

        # Log summary
        counts = sample_df["verdict"].value_counts().to_dict()
        logger.info(f"✓ Label verification done: {counts}")
        return sample_df

    except Exception as e:
        logger.warning(f"Label verification failed: {e}")
        return sample_df


# ─────────────────────────────────────────────
# Confusion-Aware Disambiguating Samples
# ─────────────────────────────────────────────

DISAMBIGUATE_PROMPT_TEMPLATE = """You are a linguist creating training data to fix a model confusion.

## The problem
The model frequently confuses **{class_a}** with **{class_b}** in this dataset.

Example misclassifications (true label → predicted):
{examples}

## Task
Generate {n_samples} sentences for class **{class_a}** that are clearly NOT {class_b}.

Each sentence should:
1. Express {class_a} unambiguously
2. Contain specific cues (words, phrases, context) that distinguish it from {class_b}
3. Be 5-25 words long
4. Match social media tweet style

## STRICT OUTPUT FORMAT
Return ONLY a JSON array of strings. No preamble. No markdown fences.

Generate exactly {n_samples} sentences now:"""


def generate_disambiguating_samples(
    class_a: str,
    class_b: str,
    n_samples: int,
    misclassified_examples: list,
    backend: str = "anthropic",
    model: str = "claude-sonnet-4-5",
) -> list:
    """
    Generate sentences for class_a that emphasize the boundary with class_b.
    Useful for fixing systematic confusion patterns (e.g. love vs joy).
    """
    examples_text = "\n".join(
        f"  - \"{ex[:150]}\" (truly {class_a}, model said {class_b})"
        for ex in misclassified_examples[:5]
    )

    prompt = DISAMBIGUATE_PROMPT_TEMPLATE.format(
        class_a=class_a,
        class_b=class_b,
        n_samples=n_samples,
        examples=examples_text,
    )

    logger.info(
        f"Generating {n_samples} disambiguating samples: {class_a} vs {class_b}"
    )

    try:
        from llm_agent import _call_anthropic, _call_openai, _call_ollama
        if backend == "anthropic":
            raw = _call_anthropic(prompt, model)
        elif backend == "openai":
            raw = _call_openai(prompt, model)
        elif backend == "ollama":
            raw = _call_ollama(prompt, model)
        else:
            return []

        raw = re.sub(r"```(?:json)?", "", raw).strip()
        raw = re.sub(r"```", "", raw).strip()
        match = re.search(r"\[[\s\S]*\]", raw)
        if not match:
            return []

        sentences = json.loads(match.group())
        clean = [
            s.strip() for s in sentences
            if isinstance(s, str) and 3 <= len(s.split()) <= 50
        ]
        logger.info(f"✓ Generated {len(clean)} disambiguating samples")
        return clean

    except Exception as e:
        logger.warning(f"Disambiguation generation failed: {e}")
        return []


# ─────────────────────────────────────────────
# Main entry — runs all data engine steps based on previous results
# ─────────────────────────────────────────────

def run_data_engine(
    train_df: pd.DataFrame,
    previous_results: dict,
    exp_dir: str,
    cfg: dict,
    label_to_id: dict,
    id_to_label: dict,
) -> pd.DataFrame:
    """
    Main entry point — analyses the previous experiment and decides what data
    interventions to apply for the next training run.

    Args:
        train_df:         Current training DataFrame (text, label columns)
        previous_results: results.json from the previous experiment
        exp_dir:          Where to save augmented data + audit logs
        cfg:              Current config (we read llm_backend, llm_model,
                          data_engine_enabled, n_augment_per_class etc.)
        label_to_id:      Mapping from label name to int
        id_to_label:      Mapping from int to label name

    Returns:
        Augmented training DataFrame
    """
    if not cfg.get("data_engine_enabled", False):
        logger.info("Data engine disabled — skipping.")
        return train_df

    if not previous_results:
        logger.info("No previous results — data engine skipped on first run.")
        return train_df

    backend = cfg.get("llm_backend", "heuristic")
    model   = cfg.get("llm_model", "claude-sonnet-4-5")

    if backend == "heuristic":
        logger.info("Data engine requires real LLM backend — skipping for heuristic.")
        return train_df

    n_per_class = int(cfg.get("data_engine_samples_per_class", 30))

    # ── 1. Find worst classes from previous results ──────────────────────
    per_class_f1 = previous_results.get("test_metrics", {}).get("per_class_f1", {})
    if not per_class_f1:
        return train_df

    sorted_classes = sorted(per_class_f1.items(), key=lambda x: x[1])
    worst_classes  = sorted_classes[:2]   # bottom 2

    # ── 2. Identify confusion targets from misclassified samples ─────────
    misclassified_path = os.path.join(
        os.path.dirname(exp_dir),
        previous_results.get("exp_id", ""),
        "misclassified_samples.csv",
    )
    confusion_target = {}
    if os.path.exists(misclassified_path):
        mis_df = pd.read_csv(misclassified_path)
        for cls, _ in worst_classes:
            subset = mis_df[mis_df["true_label"] == cls]
            if not subset.empty:
                # Most common wrong prediction
                top_confusion = subset["predicted_label"].value_counts().idxmax()
                confusion_target[cls] = top_confusion

    # ── 3. Generate augmentation samples for each worst class ────────────
    all_new_rows = []
    for cls, f1 in worst_classes:
        existing = train_df[train_df["label"] == label_to_id[cls]]["text"].tolist()
        target   = confusion_target.get(cls, "any other emotion")

        new_samples = generate_augmentation_samples(
            emotion=cls,
            n_samples=n_per_class,
            current_f1=f1,
            confusion_target=target,
            existing_samples=existing,
            backend=backend,
            model=model,
            n_existing=len(existing),
        )

        for sentence in new_samples:
            all_new_rows.append({
                "text":   sentence,
                "label":  label_to_id[cls],
                "source": f"llm_augment_{cls}",
            })

    # ── 4. Confusion-aware samples for top confused pair ─────────────────
    if confusion_target and os.path.exists(misclassified_path):
        worst_cls = worst_classes[0][0]
        confused_with = confusion_target.get(worst_cls)
        if confused_with:
            mis_df = pd.read_csv(misclassified_path)
            confused_examples = mis_df[
                (mis_df["true_label"] == worst_cls)
                & (mis_df["predicted_label"] == confused_with)
            ]["text"].tolist()

            if confused_examples:
                disambig_samples = generate_disambiguating_samples(
                    class_a=worst_cls,
                    class_b=confused_with,
                    n_samples=n_per_class // 2,
                    misclassified_examples=confused_examples,
                    backend=backend,
                    model=model,
                )
                for sentence in disambig_samples:
                    all_new_rows.append({
                        "text":   sentence,
                        "label":  label_to_id[worst_cls],
                        "source": f"llm_disambig_{worst_cls}_vs_{confused_with}",
                    })

    # ── 4b. Optional label verification on previous misclassified samples ─
    if cfg.get("data_engine_verify_labels", False) and os.path.exists(misclassified_path):
        try:
            mis_df = pd.read_csv(misclassified_path)
            verified = verify_labels(
                misclassified_df=mis_df,
                n_to_check=int(cfg.get("data_engine_verify_n", 30)),
                backend=backend,
                model=model,
            )
            # Save audit report for the paper
            audit_path = os.path.join(exp_dir, "llm_label_verification.csv")
            verified.to_csv(audit_path, index=False)
            n_wrong  = (verified["verdict"].str.startswith("wrong")).sum()                        if "verdict" in verified.columns else 0
            n_ambig  = (verified["verdict"] == "ambiguous").sum()                        if "verdict" in verified.columns else 0
            logger.info(
                f"✓ Label verification: {n_wrong} wrong, {n_ambig} ambiguous "
                f"out of {len(verified)}. Audit → {audit_path}"
            )
        except Exception as e:
            logger.warning(f"Label verification failed: {e}")

    # ── 5. Combine with original training data ──────────────────────────
    if all_new_rows:
        new_df = pd.DataFrame(all_new_rows)
        combined = pd.concat(
            [train_df.assign(source="original"), new_df],
            ignore_index=True,
        )
        # Save audit log
        audit_path = os.path.join(exp_dir, "llm_generated_samples.csv")
        new_df.to_csv(audit_path, index=False)
        logger.info(
            f"✓ Data engine: added {len(new_df)} LLM-generated samples "
            f"(train: {len(train_df)} → {len(combined)}). Audit → {audit_path}"
        )
        return combined.drop(columns=["source"], errors="ignore")

    return train_df
