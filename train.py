"""
train.py — Model training with support for:
  - Cross-entropy / focal loss / label-smoothing loss
  - Class-weighted loss
  - Multiple optimizers and LR schedulers
  - Gradient clipping
  - Mixed precision (fp16)
  - Per-epoch validation metrics
"""

import logging
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from transformers import AutoModelForSequenceClassification, get_scheduler
from tqdm import tqdm

from data_loader import build_dataloaders, compute_class_weights
from metrics import compute_metrics, plot_training_curves
from utils import set_seed, Timer

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Loss functions
# ─────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Multi-class focal loss.
    γ (gamma) concentrates learning on hard, misclassified examples.
    """
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor = None, reduction: str = "mean"):
        super().__init__()
        self.gamma     = gamma
        self.weight    = weight
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt      = torch.exp(-ce_loss)
        loss    = (1 - pt) ** self.gamma * ce_loss
        return loss.mean() if self.reduction == "mean" else loss


class LabelSmoothingCE(nn.Module):
    def __init__(self, num_classes: int, smoothing: float = 0.1, weight: torch.Tensor = None):
        super().__init__()
        self.smoothing   = smoothing
        self.num_classes = num_classes
        self.weight      = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        # Smooth targets
        with torch.no_grad():
            smooth_targets = torch.full_like(log_probs, self.smoothing / (self.num_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        loss = -(smooth_targets * log_probs)
        if self.weight is not None:
            loss = loss * self.weight.unsqueeze(0)
        return loss.sum(dim=-1).mean()


def build_loss_fn(cfg: dict, class_weights: torch.Tensor = None, device: str = "cpu") -> nn.Module:
    loss_type = cfg.get("loss", "cross_entropy")
    use_weights = cfg.get("class_weights", False)
    num_labels  = cfg.get("num_labels", 6)

    w = class_weights.to(device) if (use_weights and class_weights is not None) else None

    if loss_type == "focal_loss":
        logger.info("Using FocalLoss (γ=2.0)")
        return FocalLoss(gamma=2.0, weight=w).to(device)

    elif loss_type == "label_smoothing":
        smoothing = float(cfg.get("label_smoothing", 0.1))
        logger.info(f"Using Label-Smoothing CE (epsilon={smoothing})")
        return LabelSmoothingCE(num_classes=num_labels, smoothing=smoothing, weight=w).to(device)

    else:  # cross_entropy
        logger.info(f"Using CrossEntropyLoss (class_weights={use_weights})")
        return nn.CrossEntropyLoss(weight=w).to(device)


# ─────────────────────────────────────────────
# Optimizer & scheduler
# ─────────────────────────────────────────────

def build_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    lr           = float(cfg.get("learning_rate", 2e-5))
    weight_decay = float(cfg.get("weight_decay", 0.01))
    opt_name     = cfg.get("optimizer", "adamw").lower()
    decay_rate   = float(cfg.get("layerwise_lr_decay", 1.0))

    no_decay = ["bias", "LayerNorm.weight"]

    if decay_rate < 1.0:
        # ── Layerwise LR decay ────────────────────────────────────────────
        # Each layer gets LR multiplied by decay_rate^(depth_from_top)
        # e.g. decay=0.95: top layer=lr, next=lr*0.95, next=lr*0.95^2 ...
        named_params = list(model.named_parameters())
        # Group by layer depth — find all unique layer indices
        layer_names = []
        for n, _ in named_params:
            parts = [p for p in n.split(".") if p.isdigit()]
            layer_names.append(int(parts[0]) if parts else -1)
        max_layer = max(layer_names) if layer_names else 0

        params = []
        for (n, p), layer_idx in zip(named_params, layer_names):
            depth    = max_layer - layer_idx if layer_idx >= 0 else max_layer + 1
            layer_lr = lr * (decay_rate ** depth)
            wd       = 0.0 if any(nd in n for nd in no_decay) else weight_decay
            params.append({"params": [p], "lr": layer_lr, "weight_decay": wd})

        logger.info(
            f"Layerwise LR decay={decay_rate} | "
            f"top_lr={lr:.2e} | bottom_lr={lr * decay_rate**max_layer:.2e}"
        )
    else:
        # ── Standard param groups (no decay) ─────────────────────────────
        params = [
            {"params": [p for n, p in model.named_parameters()
                        if not any(nd in n for nd in no_decay)],
             "weight_decay": weight_decay},
            {"params": [p for n, p in model.named_parameters()
                        if any(nd in n for nd in no_decay)],
             "weight_decay": 0.0},
        ]

    if opt_name == "adam":
        return torch.optim.Adam(params, lr=lr)
    elif opt_name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    else:
        return torch.optim.AdamW(params, lr=lr)


# ─────────────────────────────────────────────
# Single epoch train
# ─────────────────────────────────────────────

def train_one_epoch(
    model, loader, optimizer, loss_fn, scheduler,
    scaler, device, grad_clip, use_fp16,
    grad_accum_steps: int = 1,
) -> float:
    """
    Train for one epoch with optional gradient accumulation.

    grad_accum_steps: accumulate gradients over N batches before stepping.
    Effective batch size = batch_size × grad_accum_steps.
    Useful on Colab T4 where large batches cause OOM.
    """
    model.train()
    total_loss   = 0.0
    accum_loss   = 0.0
    optimizer.zero_grad()

    for step, batch in enumerate(tqdm(loader, desc="  Train", leave=False)):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)

        if use_fp16:
            with autocast():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss    = loss_fn(outputs.logits, labels) / grad_accum_steps
            scaler.scale(loss).backward()
        else:
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss    = loss_fn(outputs.logits, labels) / grad_accum_steps
            loss.backward()

        accum_loss += loss.item()

        # Step only every grad_accum_steps batches (or at last batch)
        if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
            if use_fp16:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            scheduler.step()
            optimizer.zero_grad()
            total_loss += accum_loss
            accum_loss  = 0.0

    return total_loss / (len(loader) / grad_accum_steps)


# ─────────────────────────────────────────────
# Validation pass
# ─────────────────────────────────────────────

@torch.no_grad()
def evaluate_loader(model, loader, loss_fn, device, label_names) -> dict:
    model.eval()
    total_loss = 0.0
    all_preds, all_true = [], []

    for batch in tqdm(loader, desc="  Eval ", leave=False):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss    = loss_fn(outputs.logits, labels)
        preds   = outputs.logits.argmax(dim=-1)

        total_loss += loss.item()
        all_preds.extend(preds.cpu().tolist())
        all_true.extend(labels.cpu().tolist())

    metrics = compute_metrics(all_true, all_preds, label_names)
    metrics["loss"] = total_loss / len(loader)
    return metrics, all_true, all_preds


# ─────────────────────────────────────────────
# Full training pipeline
# ─────────────────────────────────────────────

def train_model(cfg: dict, exp_dir: str, previous_results: dict = None) -> dict:
    """
    Full training pipeline. Returns a dict with training history and final metrics.

    Args:
        cfg:              Experiment configuration dict.
        exp_dir:          Path to save artefacts (model checkpoint, curves).
        previous_results: Results dict from the previous experiment, used by the
                          LLM Data Engine to decide on augmentation strategies.
    """
    seed       = cfg.get("seed", 42)
    set_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")

    # ── Data (with optional LLM data engine) ──────────────────────────────
    logger.info("Building DataLoaders …")
    train_loader, val_loader, test_loader, label_names = build_dataloaders(
        cfg, previous_results=previous_results, exp_dir=exp_dir
    )
    num_labels = len(label_names)

    # ── Class weights (computed before model init) ────────────────────────
    class_weights = None
    if cfg.get("class_weights", False):
        class_weights = compute_class_weights(train_loader, num_labels)

    # ── Model ─────────────────────────────────────────────────────────────
    model_name = cfg["model_name"]
    dropout    = cfg.get("dropout", 0.1)
    logger.info(f"Loading model: {model_name}")

    # Load config first and patch dropout fields that exist in this architecture.
    # Passing dropout kwargs directly to from_pretrained fails for DistilBERT
    # (uses seq_classif_dropout) vs BERT/RoBERTa (uses hidden_dropout_prob).
    from transformers import AutoConfig
    model_cfg = AutoConfig.from_pretrained(model_name, num_labels=num_labels)
    classifier_dropout = cfg.get("classifier_dropout", None)
    for field in (
        "hidden_dropout_prob",           # BERT, RoBERTa, ALBERT
        "attention_probs_dropout_prob",  # BERT, RoBERTa
        "seq_classif_dropout",           # DistilBERT
        "dropout",                       # some models
    ):
        if hasattr(model_cfg, field):
            setattr(model_cfg, field, dropout)

    # Classifier head dropout — separate from backbone dropout
    if classifier_dropout is not None:
        for field in ("classifier_dropout", "seq_classif_dropout"):
            if hasattr(model_cfg, field):
                setattr(model_cfg, field, float(classifier_dropout))
        logger.info(f"Classifier dropout overridden: {classifier_dropout}")
    else:
        if hasattr(model_cfg, "classifier_dropout"):
            setattr(model_cfg, "classifier_dropout", dropout)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        config=model_cfg,
        ignore_mismatched_sizes=True,
    )
    model = model.to(device)

    # ── Loss, optimiser, scheduler ────────────────────────────────────────
    loss_fn   = build_loss_fn(cfg, class_weights, device)
    optimizer = build_optimizer(model, cfg)

    epochs        = int(cfg.get("epochs", 3))
    warmup_ratio  = float(cfg.get("warmup_ratio", 0.1))
    total_steps   = len(train_loader) * epochs
    warmup_steps  = math.ceil(total_steps * warmup_ratio)

    scheduler = get_scheduler(
        cfg.get("scheduler", "linear"),
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    use_fp16   = cfg.get("fp16", False) and device == "cuda"
    scaler     = GradScaler() if use_fp16 else None
    grad_clip  = float(cfg.get("gradient_clip", 1.0))

    # ── Training loop ─────────────────────────────────────────────────────
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}
    best_f1    = -1.0
    best_state = None
    timer      = Timer()
    timer.start()

    logger.info(f"Training for {epochs} epochs …")
    for epoch in range(1, epochs + 1):
        logger.info(f"─── Epoch {epoch}/{epochs} ───")

        train_loss = train_one_epoch(
            model, train_loader, optimizer, loss_fn, scheduler,
            scaler, device, grad_clip, use_fp16,
            grad_accum_steps=int(cfg.get("gradient_accumulation_steps", 1)),
        )

        val_metrics, _, _ = evaluate_loader(
            model, val_loader, loss_fn, device, label_names
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_f1"].append(val_metrics["macro_f1"])

        logger.info(
            f"  Train loss: {train_loss:.4f} | "
            f"Val loss: {val_metrics['loss']:.4f} | "
            f"Val acc: {val_metrics['accuracy']:.4f} | "
            f"Val macro-F1: {val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_f1:
            best_f1    = val_metrics["macro_f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            # Save best model checkpoint to disk for resume / reuse
            ckpt_path = f"{exp_dir}/best_model.pt"
            torch.save({
                "model_state_dict": best_state,
                "epoch":            epoch,
                "val_f1":           best_f1,
                "val_acc":          val_metrics["accuracy"],
                "cfg":              cfg,
            }, ckpt_path)
            logger.info(f"  ✓ New best val macro-F1: {best_f1:.4f} — checkpoint saved → {ckpt_path}")

    train_time = timer.elapsed()

    # ── Restore best checkpoint ───────────────────────────────────────────
    logger.info("Restoring best checkpoint for test evaluation …")
    model.load_state_dict(best_state)
    model = model.to(device)

    # ── Test evaluation ───────────────────────────────────────────────────
    test_metrics, test_true, test_pred = evaluate_loader(
        model, test_loader, loss_fn, device, label_names
    )
    logger.info(
        f"TEST — acc: {test_metrics['accuracy']:.4f} | "
        f"macro-F1: {test_metrics['macro_f1']:.4f}"
    )

    # ── Save training curves ──────────────────────────────────────────────
    curves_path = f"{exp_dir}/training_curves.png"
    plot_training_curves(history, curves_path)

    return {
        "history":        history,
        "train_time_sec": train_time,
        "best_val_f1":    best_f1,
        "test_metrics":   test_metrics,
        "test_true":      test_true,
        "test_pred":      test_pred,
        "label_names":    label_names,
        "model":          model,
        "test_loader":    test_loader,
    }
