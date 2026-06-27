#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
FULL MLP->TCN REPLACEMENT (ALL BLOCKS) for ETS direction classification
======================================================================

What this script does (IMPORTANT):
- Loads your local 4-bit Mistral from: /workspace/baseline_model
- REPLACES **EVERY** transformer block's .mlp with a TemporalConvNet module (token-time TCN)
- Freezes all other Mistral params (attention, embeddings, norms, etc.)
- Trains ONLY:
    1) all TCN-MLP replacements (gated, near-identity init)
    2) a small linear classifier head (3 classes: down/flat/up)

This is NOT the "precompute embeddings then train outside LLM" pipeline.
This is an explicit architectural experiment: "Mistral backbone with temporalized FFN everywhere".

SAVE AS:
    train_ets_full_mlp_tcn_replacement.py

RUN (safe defaults for 8GB VRAM):
python3 train_ets_full_mlp_tcn_replacement.py \
  --prices_csv dataset/ets_price_for_llm.csv \
  --news_dir dataset/news \
  --epochs 2 \
  --batch 1 \
  --accum 16 \
  --seq_len 192 \
  --pool mean \
  --mid_ch 128 \
  --stages 2 \
  --kernel 2

If OOM:
- reduce --seq_len (128)
- keep --batch 1
- increase --accum
"""

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import math
import random
import argparse
import numpy as np
from pathlib import Path
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from collections import Counter
import numpy as np
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    get_linear_schedule_with_warmup,
)
from torch import amp


# ===================== ARGS =====================
p = argparse.ArgumentParser()
p.add_argument("--news_dir", type=str, default="dataset/news")
p.add_argument("--prices_csv", type=str, default="dataset/ets_price_for_llm.csv")
p.add_argument("--model_path", type=str, default="/workspace/baseline_model")
p.add_argument("--seed", type=int, default=42)

p.add_argument("--epochs", type=int, default=2)
p.add_argument("--batch", type=int, default=1)
p.add_argument("--accum", type=int, default=16)
p.add_argument("--workers", type=int, default=0)
p.add_argument("--seq_len", type=int, default=192)
p.add_argument("--window", type=int, default=14)

p.add_argument("--horizon", type=int, default=3)
p.add_argument("--thr", type=float, default=0.002)
p.add_argument("--max_docs_per_day", type=int, default=3)
p.add_argument("--min_words", type=int, default=30)

p.add_argument("--pool", choices=["mean", "last"], default="mean")
p.add_argument("--agg", choices=["last", "mean"], default="last")

# Full MLP/FFN replacement parameters
p.add_argument("--tcn_layers", type=str, default="12,16,20")
p.add_argument("--mid_ch", type=int, default=256)
p.add_argument("--kernel_size", type=int, default=2)
p.add_argument("--dropout", type=float, default=0.05)

# Training hyperparams
p.add_argument("--lr_tcn", type=float, default=1e-3)
p.add_argument("--lr_gate", type=float, default=5e-3)
p.add_argument("--lr_clf", type=float, default=3e-4)
p.add_argument("--wd_tcn", type=float, default=0.01)
p.add_argument("--clip", type=float, default=1.0)
p.add_argument("--gate_warmup", type=int, default=200)

args = p.parse_args()
TCN_LAYERS = [int(x) for x in args.tcn_layers.split(",") if x.strip()]
assert args.window >= 2
assert TCN_LAYERS, "--tcn_layers must contain at least one layer index"


# ===================== PATHS =====================
NEWS_DIR = Path(args.news_dir)
MISTRAL_INPUT_DIR = NEWS_DIR / "mistral_input"
MARKET_STATE_DIR = NEWS_DIR / "market_state"
META_CSV = NEWS_DIR / "docs_meta.csv"
PRICES_CSV = Path(args.prices_csv)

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
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass


# ===================== HELPERS =====================
def read_text(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""

def direction_label(ret: float, thr: float) -> int:
    # 0=down, 1=flat, 2=up
    if ret > thr:
        return 2
    if ret < -thr:
        return 0
    return 1

def pooled_last_hidden(last_hidden_state: torch.Tensor, attn: torch.Tensor, pool: str):
    # last_hidden_state: [B,T,H], attn: [B,T]
    if pool == "mean":
        mask = attn.unsqueeze(-1).to(last_hidden_state.dtype)
        return (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
    else:
        idx = attn.sum(dim=1) - 1
        idx = idx.clamp(min=0)
        b = torch.arange(last_hidden_state.size(0), device=last_hidden_state.device)
        return last_hidden_state[b, idx, :]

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


# ===================== TCN-MLP replacement (token-time) =====================
class CausalDWConv1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 2, dilation: int = 1):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.pad = pad
        self.conv = nn.Conv1d(
            channels, channels, kernel_size,
            padding=pad, dilation=dilation,
            groups=channels, bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,C,T]
        y = self.conv(x)
        if self.pad > 0:
            y = y[:, :, :-self.pad]
        return y

class BottleneckTCNBlock(nn.Module):
    def __init__(self, hidden: int, mid: int, kernel_size: int = 2, dilation: int = 1, dropout: float = 0.05):
        super().__init__()
        self.inp = nn.Conv1d(hidden, mid, 1, bias=True)
        self.tcn = CausalDWConv1d(mid, kernel_size, dilation)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.out = nn.Conv1d(mid, hidden, 1, bias=True)

    def forward(self, x_bth: torch.Tensor) -> torch.Tensor:
        # x_bth: [B,T,H] -> conv over token-time T
        x = x_bth.transpose(1, 2)  # [B,H,T]
        y = self.inp(x)            # [B,mid,T]
        y = self.tcn(y)
        y = self.act(y)
        y = self.drop(y)
        y = self.out(y)            # [B,H,T]
        return y.transpose(1, 2)   # [B,T,H]

class TemporalMLPReplacement(nn.Module):
    """
    Replaces the original token-wise FFN (MLP) with a causal temporal operator over tokens.
    Gated near-identity start (gate=0, out-proj zeros) to preserve pretrained behavior initially.
    """
    def __init__(self, hidden: int, mid: int, kernel_size: int = 2, stages: int = 2, dilation1: int = 1, dilation2: int = 2, dropout: float = 0.05):
        super().__init__()
        self.b1 = BottleneckTCNBlock(hidden, mid, kernel_size, dilation=dilation1, dropout=dropout)
        self.use_b2 = stages == 2
        if self.use_b2:
            self.b2 = BottleneckTCNBlock(hidden, mid, kernel_size, dilation=dilation2, dropout=dropout)

        self.gate = nn.Parameter(torch.tensor(0.02, dtype=torch.float32))

        # Trainable small-gate initialization.
        # Do not zero the output projections together with a zero gate,
        # otherwise the TCN branch starts dead and receives almost no gradient.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,T,H]
        y = self.b1(x)
        if self.use_b2:
            y = y + self.b2(x)  # parallel-ish, keeps scale stable
        return self.gate.to(x.dtype) * y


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

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb,
    device_map={"": 0},
    low_cpu_mem_usage=True,
)
model.config.use_cache = False

# (helps memory a bit; safe for training adapters)
try:
    model.gradient_checkpointing_enable()
except Exception:
    pass

layers = model.model.layers
hidden = model.config.hidden_size
dev = next(model.parameters()).device



# ===================== REPLACE SELECTED MLP/FFN BLOCKS =====================
tcns = nn.ModuleList()

# Dilation pattern: cycle to avoid insane receptive fields
# (token-time is short anyway: seq_len <= ~256)
dil_cycle = [1, 1, 2, 2, 4, 4]

bad_layers = [li for li in TCN_LAYERS if li < 0 or li >= len(layers)]
if bad_layers:
    raise ValueError(f"Invalid TCN layers {bad_layers}; model has {len(layers)} layers")

for li in TCN_LAYERS:
    d1 = dil_cycle[li % len(dil_cycle)]
    d2 = min(8, d1 * 2)

    tcn_mlp = TemporalMLPReplacement(
        hidden=hidden,
        mid=int(args.mid_ch),
        kernel_size=int(args.kernel_size),
        stages=2,
        dilation1=d1,
        dilation2=d2,
        dropout=float(args.dropout),
    ).to(dev)

    layers[li].mlp = tcn_mlp
    tcns.append(tcn_mlp)

# Freeze EVERYTHING first
for p_ in model.parameters():
    p_.requires_grad = False

# Unfreeze only the replacement TCN MLPs
for t in tcns:
    for p_ in t.parameters():
        p_.requires_grad = True

# Classification head
clf = nn.Linear(hidden, 3).to(dev)
for p_ in clf.parameters():
    p_.requires_grad = True

def count_trainable(*mods):
    return sum(p_.numel() for m in mods for p_ in m.parameters() if p_.requires_grad)

tcn_trainable = count_trainable(tcns)
clf_trainable = count_trainable(clf)
total_trainable = tcn_trainable + clf_trainable
print(f"[SETUP] selected_tcn_layers={TCN_LAYERS}")
print(f"[SETUP] hidden_size={hidden}")
print(
    f"[SETUP] mid_ch={args.mid_ch} kernel_size={args.kernel_size} "
    f"dropout={args.dropout}"
)
print(
    f"[SETUP] trainable_params total={total_trainable:,} "
    f"tcn={tcn_trainable:,} classifier={clf_trainable:,}"
)
print(
    f"[SETUP] batch={args.batch} accumulation={args.accum} "
    f"effective_batch={int(args.batch) * int(args.accum)} epochs={args.epochs}"
)
print(
    "[SETUP] quantization load_in_4bit=True use_double_quant=True "
    "quant_type=nf4 compute_dtype=torch.float16"
)


# ===================== DATA: build daily samples (same as your pipeline) =====================
meta = pd.read_csv(META_CSV)
meta["date"] = meta["date"].astype(str).str[:10]

px = pd.read_csv(PRICES_CSV)
px["date"] = px["date"].astype(str).str[:10]
px = px.sort_values("date").reset_index(drop=True)
assert "price" in px.columns, f"prices_csv must contain column 'price'. Got: {list(px.columns)}"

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


    def compact_words(s, n):
        s = str(s).replace("\n", " ")
        s = " ".join(s.split())
        return " ".join(s.split()[:n])


    policy_text = ("\n ".join(news_texts)) if news_texts else "no documents"
    market_text = read_text(ms_path).strip()

    # Compact format for seq_len=96.
    # Put policy first because it is the main explanatory signal.
    policy_text = compact_words(policy_text, 65)
    market_text = compact_words(market_text, 25)

    text = (
            "EU ETS input. "
            "Policy and news signal: " + policy_text + " "
                                                       "Market state: " + market_text
    )

    if len(text.split()) < int(args.min_words):
        continue

    p0 = float(price_by_date[d0])
    p1 = float(price_by_date[d1])
    ret = (p1 / p0) - 1.0
    y = direction_label(ret, thr)

    texts.append(text)
    labels.append(y)

assert len(texts) >= 200, f"Too few daily samples: {len(texts)}"
print(f"[DATA] Samples: {len(texts)} (horizon={H}, thr={thr}, max_docs_per_day={args.max_docs_per_day})")


# ===================== BUILD WINDOW SEQUENCES =====================
W = int(args.window)
X, Y = [], []
for i in range(W, len(texts)):
    X.append(texts[i-W:i])
    Y.append(labels[i])

assert len(X) >= 50, f"Too few window samples: {len(X)}"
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


split = int(0.8 * len(X))
train_ds = WindowTextDataset(X[:split], Y[:split])
test_ds = WindowTextDataset(X[split:], Y[split:])
loader_kwargs = dict(
    num_workers=int(args.workers),
    pin_memory=True,
    collate_fn=collate_window_batch,
)
train_loader = DataLoader(
    train_ds, batch_size=int(args.batch), shuffle=True, **loader_kwargs
)
test_loader = DataLoader(
    test_ds, batch_size=int(args.batch), shuffle=False, **loader_kwargs
)


def forward_windows(windows):
    batch_size = len(windows)
    flat_texts = [text for window_texts in windows for text in window_texts]
    encoded = tok(
        flat_texts,
        padding=True,
        truncation=True,
        max_length=int(args.seq_len),
        return_tensors="pt",
    )
    ids_b = encoded["input_ids"].to(dev, non_blocking=True)
    att_b = encoded["attention_mask"].to(dev, non_blocking=True)

    out = model.model(
        input_ids=ids_b,
        attention_mask=att_b,
        return_dict=True,
    )
    daily_rep = pooled_last_hidden(out.last_hidden_state, att_b, args.pool)
    daily_rep = daily_rep.reshape(batch_size, W, hidden)
    window_rep = (
        daily_rep[:, -1, :]
        if args.agg == "last"
        else daily_rep.mean(dim=1)
    )
    return clf(window_rep.to(clf.weight.dtype))

train_counts, train_majority = print_class_distribution("ETS train", Y[:split])
test_counts, test_majority = print_class_distribution("ETS test", Y[split:])

# ===================== OPT / SCHED =====================
tcn_params = [
    parameter
    for tcn in tcns
    for parameter in tcn.parameters()
    if parameter.requires_grad and parameter is not tcn.gate
]
gate_params = [tcn.gate for tcn in tcns if tcn.gate.requires_grad]
clf_params = [parameter for parameter in clf.parameters() if parameter.requires_grad]
trainable_params = tcn_params + gate_params + clf_params

opt = optim.AdamW(
    [
        {
            "params": tcn_params,
            "lr": float(args.lr_tcn),
            "weight_decay": float(args.wd_tcn),
        },
        {
            "params": gate_params,
            "lr": float(args.lr_gate),
            "weight_decay": 0.0,
        },
        {
            "params": clf_params,
            "lr": float(args.lr_clf),
            "weight_decay": 0.0,
        },
    ]
)

steps_per_epoch = len(train_loader)
eff_updates_ep = math.ceil(steps_per_epoch / int(args.accum))
total_eff_updates = eff_updates_ep * int(args.epochs)
warmup = min(200, max(1, total_eff_updates // 10))
sched = get_linear_schedule_with_warmup(
    opt,
    num_warmup_steps=warmup,
    num_training_steps=total_eff_updates,
)
ce = nn.CrossEntropyLoss()
scaler = amp.GradScaler("cuda", enabled=torch.cuda.is_available())

print(
    f"[TRAIN] batch={args.batch} accum={args.accum} "
    f"eff_batch={int(args.batch) * int(args.accum)} epochs={args.epochs} "
    f"eff_updates/epoch={eff_updates_ep} warmup={warmup}"
)


# ===================== TRAIN =====================
effective_update = 0
accum = int(args.accum)
gate_warmup = int(args.gate_warmup)

for epoch in range(int(args.epochs)):
    model.train()
    clf.train()
    opt.zero_grad(set_to_none=True)

    for step, (text_windows, y_b) in enumerate(train_loader, start=1):
        y_b = y_b.to(dev, non_blocking=True)

        with amp.autocast("cuda", dtype=AMP_DTYPE, enabled=torch.cuda.is_available()):
            logits = forward_windows(text_windows)
            loss = ce(logits, y_b)

        scaler.scale(loss / accum).backward()

        if step % accum == 0 or step == steps_per_epoch:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable_params, float(args.clip))
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)

            effective_update += 1
            gate_cap = min(1.0, effective_update / max(1, gate_warmup))
            with torch.no_grad():
                for gate in gate_params:
                    gate.clamp_(-gate_cap, gate_cap)

        if step == 1 or step % 20 == 0:
            with torch.no_grad():
                pred = logits.argmax(dim=-1)
                accuracy = (pred == y_b).float().mean().item()
            update_in_epoch = (step + accum - 1) // accum
            print(
                f"Epoch {epoch+1}/{args.epochs} "
                f"Step {update_in_epoch}/{eff_updates_ep} "
                f"Loss {loss.item():.4f} Acc {accuracy:.3f}"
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
    f"\nTest metrics (PEFT TCN, agg={args.agg}, window={args.window}): "
    f"accuracy={acc:.4f}, balanced_accuracy={bal_acc:.4f}, macro_f1={macro_f1:.4f} "
    f"(seq_samples={len(X)}, train={len(train_ds)}, test={len(test_ds)})"
)

print("\nConfusion matrix rows=true classes, columns=predicted classes:")
print(cm)
