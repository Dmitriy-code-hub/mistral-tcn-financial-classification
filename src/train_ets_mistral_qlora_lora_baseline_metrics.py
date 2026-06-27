#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute-fair Adapter baseline on PRECOMPUTED EMBEDDINGS (ETS)
============================================================

Same pipeline as your no_tcn_on_embeddings:
1) build daily texts
2) tokenize once
3) precompute DAILY embeddings E with frozen 4-bit Mistral
4) build WINDOW sequences X (Nseq, W, H)

Difference vs no_tcn_on_embeddings:
- instead of linear clf on last/mean, train an ADAPTER (bottleneck MLP) + clf.
- NO TCN. NO Mistral calls during training.

SAVE AS:
  train_ets_embedding_adapter_baseline.py
"""

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import math, random, argparse
import numpy as np
from pathlib import Path
import pandas as pd
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, get_linear_schedule_with_warmup
from torch import amp
from peft import get_peft_model, LoraConfig, TaskType, prepare_model_for_kbit_training


# ===================== ARGS =====================
p = argparse.ArgumentParser()
p.add_argument("--news_dir", type=str, required=True)
p.add_argument("--prices_csv", type=str, required=True)

p.add_argument("--epochs", type=int, default=3)
p.add_argument("--batch", type=int, default=2)
p.add_argument("--accum", type=int, default=8)
p.add_argument("--seq_len", type=int, default=256)
p.add_argument("--workers", type=int, default=0)

p.add_argument("--window", type=int, default=14)
p.add_argument("--horizon", type=int, default=3)
p.add_argument("--thr", type=float, default=0.002)

p.add_argument("--max_docs_per_day", type=int, default=3)
p.add_argument("--min_words", type=int, default=30)

p.add_argument("--pool", choices=["mean","last"], default="mean")

# QLoRA
p.add_argument("--model_path", type=str, default="/workspace/baseline_model")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--lora_layers", type=str, default="12,16,20")
p.add_argument("--lora_r", type=int, default=16)
p.add_argument("--lora_alpha", type=int, default=32)
p.add_argument("--lora_dropout", type=float, default=0.05)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--weight_decay", type=float, default=0.0)
p.add_argument("--clip_norm", type=float, default=1.0)

# imbalance handling
p.add_argument("--class_weight_mode", choices=["none", "inverse"], default="inverse",
               help="inverse = use inverse-frequency class weights in CrossEntropyLoss")
p.add_argument("--balanced_sampler", action="store_true",
               help="use WeightedRandomSampler for the train split")

# baseline aggregation
p.add_argument("--agg", choices=["last","mean"], default="last",
               help="aggregate window before adapter (last day vs mean over window)")

args = p.parse_args()
assert args.window >= 2
LORA_LAYERS = [int(x) for x in args.lora_layers.split(",") if x.strip()]

# ===================== PATHS =====================
NEWS_DIR = Path(args.news_dir)
MISTRAL_INPUT_DIR = NEWS_DIR / "mistral_input"
MARKET_STATE_DIR  = NEWS_DIR / "market_state"
META_CSV          = NEWS_DIR / "docs_meta.csv"
PRICES_CSV        = Path(args.prices_csv)

MODEL_PATH = args.model_path
for pth in [NEWS_DIR, MISTRAL_INPUT_DIR, MARKET_STATE_DIR, META_CSV, PRICES_CSV]:
    assert pth.exists(), f"Missing: {pth}"

# ===================== CONFIG =====================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP_DTYPE = torch.float16

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

# ===================== HELPERS =====================
def read_text(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""

def direction_label(ret: float, thr: float) -> int:
    if ret > thr: return 2
    if ret < -thr: return 0
    return 1

def pooled_repr(hs, attention_mask, pool="mean"):
    """
    Pool token-level hidden states into one vector per text.

    hs: tensor [B, T, H], normally out.hidden_states[-1]
    attention_mask: tensor [B, T]
    """
    if hasattr(hs, "last_hidden_state"):
        hs = hs.last_hidden_state
    elif hasattr(hs, "hidden_states"):
        hs = hs.hidden_states[-1]

    if pool == "last":
        idx = attention_mask.sum(dim=1).clamp(min=1) - 1
        idx = idx.to(hs.device)
        return hs[torch.arange(hs.size(0), device=hs.device), idx]

    mask = attention_mask.to(hs.device).unsqueeze(-1).to(hs.dtype)
    return (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


def batch_maxlen(attn_mask: torch.Tensor, min_len=32) -> int:
    L = int(attn_mask.sum(dim=1).max().item())
    return max(L, min_len)

def print_class_distribution(name, y):
    counts = Counter(y)
    total = len(y)
    majority_baseline = max(counts.values()) / total

    print(f"\n[{name}] class distribution")
    for cls in sorted(counts):
        print(f"class {cls}: {counts[cls]} ({counts[cls] / total:.4f})")
    print(f"majority baseline: {majority_baseline:.4f}")

    return counts, majority_baseline


def compute_metrics_no_sklearn(y_true, y_pred, labels=None):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if labels is None:
        labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))

    accuracy = float((y_true == y_pred).mean())

    recalls = []
    f1s = []
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    label_to_idx = {label: i for i, label in enumerate(labels)}

    for t, p in zip(y_true, y_pred):
        cm[label_to_idx[t], label_to_idx[p]] += 1

    for label in labels:
        tp = int(((y_true == label) & (y_pred == label)).sum())
        fp = int(((y_true != label) & (y_pred == label)).sum())
        fn = int(((y_true == label) & (y_pred != label)).sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        recalls.append(recall)
        f1s.append(f1)

    balanced_accuracy = float(np.mean(recalls))
    macro_f1 = float(np.mean(f1s))

    return accuracy, balanced_accuracy, macro_f1, cm


def print_report_no_sklearn(y_true, y_pred, labels=None):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if labels is None:
        labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))

    print("\nClassification report:")
    print("class\tprecision\trecall\tf1\tsupport")

    macro_precision = []
    macro_recall = []
    macro_f1 = []

    for label in labels:
        tp = int(((y_true == label) & (y_pred == label)).sum())
        fp = int(((y_true != label) & (y_pred == label)).sum())
        fn = int(((y_true == label) & (y_pred != label)).sum())
        support = int((y_true == label).sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        macro_precision.append(precision)
        macro_recall.append(recall)
        macro_f1.append(f1)

        print(f"{label}\t{precision:.4f}\t\t{recall:.4f}\t{f1:.4f}\t{support}")

    print(
        f"macro\t{float(np.mean(macro_precision)):.4f}\t\t"
        f"{float(np.mean(macro_recall)):.4f}\t"
        f"{float(np.mean(macro_f1)):.4f}\t{len(y_true)}"
    )

# ===================== LOAD MISTRAL (4-bit) =====================
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

tok = AutoTokenizer.from_pretrained(MODEL_PATH)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "left"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, quantization_config=bnb, device_map={"": 0}, low_cpu_mem_usage=True
)
model.config.use_cache = False

try:
    if hasattr(model, "peft_config"):
        print("[QLoRA] Existing PEFT detected -> unloading.")
        model = model.unload()
except Exception:
    pass

model = prepare_model_for_kbit_training(
    model, use_gradient_checkpointing=False
)
hidden = model.config.hidden_size
dev = next(model.parameters()).device


# ===================== LoRA TARGET MODULES =====================
def get_layers_root_and_count(m: nn.Module):
    if hasattr(m, "model") and hasattr(m.model, "layers"):
        return "model.layers", len(m.model.layers)
    if hasattr(m, "model") and hasattr(m.model, "model") and hasattr(m.model.model, "layers"):
        return "model.model.layers", len(m.model.model.layers)
    raise RuntimeError("Could not find model.layers or model.model.layers.")


def is_linear_like(module: nn.Module) -> bool:
    weight = getattr(module, "weight", None)
    return weight is not None and torch.is_tensor(weight) and weight.dim() == 2


def detect_lora_full_module_names(m: nn.Module, layer_idxs):
    root, count = get_layers_root_and_count(m)
    bad = [idx for idx in layer_idxs if idx < 0 or idx >= count]
    if bad:
        raise RuntimeError(f"Invalid layer indices {bad}; model has {count} layers.")

    picked = []
    for name, module in m.named_modules():
        if not is_linear_like(module):
            continue
        if not any(name.startswith(f"{root}.{idx}.") for idx in layer_idxs):
            continue
        low = name.lower()
        if any(key in low for key in ["self_attn", ".attn", "attention", ".mlp", ".ffn"]):
            picked.append(name)

    picked = sorted(dict.fromkeys(picked))
    if not picked:
        raise RuntimeError("No Linear-like LoRA targets found.")
    return root, picked


layers_root, target_modules_full = detect_lora_full_module_names(model, LORA_LAYERS)
layer_alt = "|".join(str(idx) for idx in LORA_LAYERS)
target_regex = (
    rf"{layers_root}\.({layer_alt})\."
    rf"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
    rf"mlp\.(up_proj|down_proj|gate_proj))$"
)


# ===================== QLoRA APPLY =====================
lora_cfg = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=args.lora_r,
    lora_alpha=args.lora_alpha,
    lora_dropout=args.lora_dropout,
    bias="none",
    target_modules=target_regex,
)
model = get_peft_model(model, lora_cfg)
model.train()
model.print_trainable_parameters()

clf = nn.Linear(hidden, 3).to(dev)
for parameter in clf.parameters():
    parameter.requires_grad = True


def count_trainable_params():
    lora_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    clf_params = sum(p.numel() for p in clf.parameters() if p.requires_grad)
    return lora_params + clf_params, lora_params, clf_params


total_trainable, lora_trainable, clf_trainable = count_trainable_params()
print(f"[SETUP] device={dev} hidden={hidden} pool={args.pool}")
print(f"[QLoRA] layers_root={layers_root}")
print(f"[QLoRA] layers_to_transform={LORA_LAYERS}")
print(f"[QLoRA] target_modules_full={len(target_modules_full)}")
print(f"[QLoRA] target_regex={target_regex}")
print(
    f"[SETUP] Trainable params: total={total_trainable:,} "
    f"lora={lora_trainable:,} clf={clf_trainable:,}"
)

# ===================== BUILD DAILY TEXTS =====================
meta = pd.read_csv(META_CSV)
meta["date"] = meta["date"].astype(str).str[:10]

px = pd.read_csv(PRICES_CSV)
px["date"] = px["date"].astype(str).str[:10]
px = px.sort_values("date").reset_index(drop=True)
assert "price" in px.columns

price_by_date = dict(zip(px["date"], px["price"]))
dates = px["date"].tolist()

docs_by_date = {}
for _, r in meta.iterrows():
    d = str(r["date"])[:10]
    doc_id = str(r["doc_id"])
    pp = MISTRAL_INPUT_DIR / f"{doc_id}.prompt.txt"
    if pp.exists():
        docs_by_date.setdefault(d, []).append(pp)

texts, labels = [], []
H = int(args.horizon)
thr = float(args.thr)

for i in range(len(dates) - H):
    d0, d1 = dates[i], dates[i + H]
    if d0 not in price_by_date or d1 not in price_by_date:
        continue

    ms_path = MARKET_STATE_DIR / f"{d0}.market.txt"
    if not ms_path.exists():
        continue

    news_paths = docs_by_date.get(d0, [])[: int(args.max_docs_per_day)]
    news_texts = [read_text(pth).strip() for pth in news_paths if pth.exists()]
    news_texts = [t for t in news_texts if t]

    text = "EU ETS DAILY INPUT\n\nMARKET STATE:\n" + read_text(ms_path).strip()
    text += "\n\nPOLICY/NEWS SIGNALS:\n"
    text += ("\n\n---\n\n".join(news_texts)) if news_texts else "(no documents)"

    if len(text.split()) < int(args.min_words):
        continue

    p0 = float(price_by_date[d0])
    p1 = float(price_by_date[d1])
    ret = (p1 / p0) - 1.0
    y = direction_label(ret, thr)

    texts.append(text)
    labels.append(y)

assert len(texts) >= max(50, args.window + 10), f"Too few samples: {len(texts)}"
print(f"[DATA] Daily samples: {len(texts)} (horizon={H}, thr={thr})")

# ===================== BUILD WINDOW SEQUENCES =====================
W = int(args.window)
X, Y = [], []
for i in range(W, len(texts)):
    X.append(texts[i-W:i])
    Y.append(labels[i])

assert len(X) >= 50
print(f"[SEQ] X=({len(X)}, {W} texts) Y=({len(Y)},)")


# ===================== SPLIT + LOADERS =====================
class WindowTextDataset(Dataset):
    def __init__(self, windows, labels):
        self.windows = windows
        self.labels = labels

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        return self.windows[index], self.labels[index]


def collate_window_batch(batch):
    windows, labels = zip(*batch)
    return list(windows), torch.tensor(labels, dtype=torch.long)


split = int(len(X) * 0.8)

NUM_CLASSES = 3

train_counts_raw = Counter(Y[:split])
total_train = len(Y[:split])

class_weights_list = []
for cls in range(NUM_CLASSES):
    count = train_counts_raw.get(cls, 0)

    if args.class_weight_mode == "inverse" and count > 0:
        # Inverse-frequency weight:
        # larger weight for rare classes, smaller weight for frequent classes.
        weight = total_train / (NUM_CLASSES * count)
    else:
        weight = 1.0

    class_weights_list.append(float(weight))

class_weights = torch.tensor(class_weights_list, dtype=torch.float32, device=dev)

print(f"\n[IMBALANCE] class_weight_mode={args.class_weight_mode}")
print("[IMBALANCE] train class counts:", dict(sorted(train_counts_raw.items())))
print("[IMBALANCE] class weights:", class_weights.detach().cpu().numpy())

train_ds = WindowTextDataset(X[:split], Y[:split])
test_ds = WindowTextDataset(X[split:], Y[split:])

loader_kwargs = dict(
    num_workers=int(args.workers),
    pin_memory=True,
    collate_fn=collate_window_batch,
)

train_sampler = None
if args.balanced_sampler:
    sample_weights = [
        float(class_weights[int(label)].detach().cpu().item())
        for label in Y[:split]
    ]
    train_sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )
    print("[IMBALANCE] balanced sampler: ON")
else:
    print("[IMBALANCE] balanced sampler: OFF")

train_loader = DataLoader(
    train_ds,
    batch_size=int(args.batch),
    shuffle=(train_sampler is None),
    sampler=train_sampler,
    **loader_kwargs,
)
test_loader = DataLoader(
    test_ds, batch_size=int(args.batch), shuffle=False, **loader_kwargs
)


def forward_windows(windows):
    batch_size = len(windows)
    flat_texts = [text for window in windows for text in window]
    encoded = tok(
        flat_texts,
        padding=True,
        truncation=True,
        max_length=int(args.seq_len),
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(dev, non_blocking=True)
    attention_mask = encoded["attention_mask"].to(dev, non_blocking=True)

    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        return_dict=True,
    )
    daily_repr = pooled_repr(out.hidden_states[-1], attention_mask, args.pool)
    daily_repr = daily_repr.reshape(batch_size, W, hidden)
    rep = daily_repr[:, -1, :] if args.agg == "last" else daily_repr.mean(dim=1)
    return clf(rep.to(clf.weight.dtype))


# ===================== OPT + SCHED =====================
trainable_params = [
    p for p in list(model.parameters()) + list(clf.parameters())
    if p.requires_grad
]
opt = optim.AdamW(
    trainable_params,
    lr=float(args.lr),
    weight_decay=float(args.weight_decay),
)
if args.class_weight_mode == "inverse":
    ce = nn.CrossEntropyLoss(weight=class_weights)
else:
    ce = nn.CrossEntropyLoss()
scaler = amp.GradScaler("cuda", enabled=torch.cuda.is_available())

steps_per_epoch = len(train_loader)
eff_updates_ep = math.ceil(steps_per_epoch / int(args.accum))
total_eff_upd = eff_updates_ep * int(args.epochs)
warmup = min(200, max(1, total_eff_upd // 10))
sched = get_linear_schedule_with_warmup(
    opt, num_warmup_steps=warmup, num_training_steps=total_eff_upd
)
print(
    f"[TRAIN] batch={args.batch} accum={args.accum} "
    f"eff_updates/epoch={eff_updates_ep} warmup={warmup}"
)

train_counts, train_majority = print_class_distribution("ETS train", Y[:split])
test_counts, test_majority = print_class_distribution("ETS test", Y[split:])

# ===================== TRAIN =====================
accum = int(args.accum)
for epoch in range(int(args.epochs)):
    model.train()
    clf.train()
    opt.zero_grad(set_to_none=True)

    for step, (text_windows, y) in enumerate(train_loader, start=1):
        y = y.to(dev, non_blocking=True)
        with amp.autocast("cuda", dtype=AMP_DTYPE, enabled=torch.cuda.is_available()):
            logits = forward_windows(text_windows)
            loss = ce(logits, y)

        scaler.scale(loss / accum).backward()

        if step % accum == 0 or step == steps_per_epoch:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable_params, float(args.clip_norm))
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)

        if step == 1 or step % 20 == 0:
            with torch.no_grad():
                pred = logits.argmax(dim=-1)
                acc = (pred == y).float().mean().item()
            eff_i = (step + accum - 1) // accum
            print(
                f"Epoch {epoch+1}/{args.epochs} Step {eff_i}/{eff_updates_ep} "
                f"Loss {loss.item():.4f} Acc {acc:.3f}"
            )


# ===================== EVAL =====================
model.eval()
clf.eval()

all_true = []
all_pred = []

with torch.no_grad():
    for text_windows, y in test_loader:
        y = y.to(dev, non_blocking=True)

        with amp.autocast("cuda", dtype=AMP_DTYPE, enabled=torch.cuda.is_available()):
            logits = forward_windows(text_windows)
            pred = logits.argmax(dim=-1)

        all_true.extend(y.detach().cpu().numpy().tolist())
        all_pred.extend(pred.detach().cpu().numpy().tolist())

acc, bal_acc, macro_f1, cm = compute_metrics_no_sklearn(
    all_true,
    all_pred,
    labels=[0, 1, 2]
)

print(
    f"\nTest metrics (PEFT QLoRA, agg={args.agg}, window={args.window}): "
    f"accuracy={acc:.4f}, balanced_accuracy={bal_acc:.4f}, macro_f1={macro_f1:.4f} "
    f"(seq_samples={len(X)}, train={len(train_ds)}, test={len(test_ds)})"
)

print("\nConfusion matrix rows=true classes, columns=predicted classes:")
print(cm)