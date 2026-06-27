import time
import argparse
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
)

parser = argparse.ArgumentParser()

parser.add_argument("--model_path", type=str, default="./baseline_model")
parser.add_argument("--data_path", type=str, required=True)

parser.add_argument("--train_n", type=int, default=4166)
parser.add_argument("--test_n", type=int, default=1042)
parser.add_argument("--val_frac", type=float, default=0.10)

parser.add_argument("--seq_len", type=int, default=96)
parser.add_argument("--batch", type=int, default=1)
parser.add_argument("--accum_steps", type=int, default=8)
parser.add_argument("--epochs", type=int, default=1)

parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--weight_decay", type=float, default=0.01)
parser.add_argument("--clip_norm", type=float, default=1.0)

parser.add_argument("--seed", type=int, default=41)

args = parser.parse_args()

SEED = args.seed
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

if not torch.cuda.is_available():
    raise SystemExit("STOP: CUDA is not available. Do not run baseline on CPU.")

dev = torch.device("cuda")

BATCH = args.batch
SEQ_LEN = args.seq_len
ACCUM = args.accum_steps
TRAIN_N = args.train_n
TEST_N = args.test_n

print(f"\n==== AAPL BASELINE CLEAN seed={SEED} ====", flush=True)
print(f"device={dev}", flush=True)

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

tok = AutoTokenizer.from_pretrained(args.model_path)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "left"

model = AutoModelForCausalLM.from_pretrained(
    args.model_path,
    quantization_config=bnb,
    device_map="auto",
)
model.config.use_cache = False

for p in model.parameters():
    p.requires_grad = False

hidden = model.config.hidden_size
clf = nn.Linear(hidden, 2).to(dev)

for p in clf.parameters():
    p.requires_grad = True

print(f"Trainable params (clf only): {sum(p.numel() for p in clf.parameters() if p.requires_grad):,}", flush=True)

df = pd.read_csv(args.data_path)

text_col = "summary" if "summary" in df.columns else "text"
assert text_col in df.columns, f"No text column. columns={list(df.columns)}"
assert "label" in df.columns, f"No label column. columns={list(df.columns)}"

df[text_col] = df[text_col].astype(str)
df = df[df[text_col].notna()].copy()
df = df[df[text_col].str.len() > 0].copy()
df["label"] = df["label"].astype(int)

# EXACT SAME SPLIT AS QLoRA / TCN MLPSTYLE
df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

train_full = df.iloc[:TRAIN_N].copy()
test_df = df.iloc[TRAIN_N:TRAIN_N + TEST_N].copy()

val_n = int(len(train_full) * args.val_frac)
train_df = train_full.iloc[:-val_n].copy()
val_df = train_full.iloc[-val_n:].copy()

train_rows = train_df[[text_col, "label"]].to_dict(orient="records")
val_rows = val_df[[text_col, "label"]].to_dict(orient="records")
test_rows = test_df[[text_col, "label"]].to_dict(orient="records")

print(f"[Data] total={len(df)} train_full={len(train_full)} train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}", flush=True)
print("[Train labels]", train_df["label"].value_counts().sort_index().to_dict(), flush=True)
print("[Val labels]", val_df["label"].value_counts().sort_index().to_dict(), flush=True)
print("[Test labels]", test_df["label"].value_counts().sort_index().to_dict(), flush=True)
print("[Test majority]", test_df["label"].value_counts(normalize=True).max(), flush=True)

def batch_iter(rows, batch_size, shuffle=False):
    idx = list(range(len(rows)))
    if shuffle:
        random.shuffle(idx)

    buf = []
    for i in idx:
        buf.append(rows[i])
        if len(buf) == batch_size:
            yield buf
            buf = []

    if buf:
        yield buf

def tok_collate(rows):
    texts = [r[text_col] for r in rows]
    labels = torch.tensor([int(r["label"]) for r in rows], dtype=torch.long)

    enc = tok(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=SEQ_LEN,
    )

    return enc["input_ids"], enc["attention_mask"], labels

def mean_pool(last_hidden, attn_mask):
    mask = attn_mask.unsqueeze(-1).to(last_hidden.dtype)
    return (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

def forward_features(input_ids, attn):
    out = model.model(
        input_ids=input_ids,
        attention_mask=attn,
        return_dict=True,
    )
    return mean_pool(out.last_hidden_state, attn)

loss_fn = nn.CrossEntropyLoss()
opt = optim.AdamW(clf.parameters(), lr=args.lr, weight_decay=args.weight_decay)

@torch.no_grad()
def eval_rows(rows, tag="TEST", threshold=0.50, print_report=True):
    model.eval()
    clf.eval()

    y_true_all = []
    y_pred_all = []
    p1_all = []
    token_count = 0

    for batch in batch_iter(rows, BATCH, shuffle=False):
        input_ids, attn, labels = tok_collate(batch)

        input_ids = input_ids.to(dev)
        attn = attn.to(dev)
        labels = labels.to(dev)

        feat = forward_features(input_ids, attn)
        logits = clf(feat.float())
        probs = torch.softmax(logits, dim=-1)
        p1 = probs[:, 1]
        pred = (p1 >= threshold).long()

        y_true_all.extend(labels.detach().cpu().numpy().astype(int).tolist())
        y_pred_all.extend(pred.detach().cpu().numpy().astype(int).tolist())
        p1_all.extend(p1.detach().cpu().numpy().astype(float).tolist())
        token_count += int(attn.sum().item())

    y_true = np.asarray(y_true_all, dtype=int)
    y_pred = np.asarray(y_pred_all, dtype=int)
    p1 = np.asarray(p1_all, dtype=float)

    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )

    try:
        roc = roc_auc_score(y_true, p1)
    except Exception:
        roc = None

    try:
        prauc = average_precision_score(y_true, p1)
    except Exception:
        prauc = None

    if print_report:
        print(f"\n=== {tag} METRICS ===")
        print("Threshold:", threshold)
        print(
            f"[p1 stats] min={p1.min():.6f} max={p1.max():.6f} "
            f"mean={p1.mean():.6f} q10={np.quantile(p1,0.10):.6f} "
            f"q50={np.quantile(p1,0.50):.6f} q90={np.quantile(p1,0.90):.6f}"
        )
        print("Accuracy:", acc)
        print("Balanced accuracy:", bacc)
        print("Macro-F1:", macro_f1)
        print(f"Precision={p:.4f} Recall={r:.4f} F1={f1:.4f}")
        print("ROC-AUC:", roc)
        print("PR-AUC:", prauc)
        print("Confusion matrix:")
        print(confusion_matrix(y_true, y_pred))
        print(classification_report(y_true, y_pred, digits=4, zero_division=0))
        print("True distribution:", dict(zip(*np.unique(y_true, return_counts=True))))
        print("Pred distribution:", dict(zip(*np.unique(y_pred, return_counts=True))))

    return {
        "acc": acc,
        "bacc": bacc,
        "macro_f1": macro_f1,
        "precision": p,
        "recall": r,
        "f1": f1,
        "roc": roc,
        "prauc": prauc,
        "tokens": token_count,
    }

def best_threshold_on_val():
    model.eval()
    clf.eval()

    y_true_all = []
    p1_all = []

    with torch.no_grad():
        for batch in batch_iter(val_rows, BATCH, shuffle=False):
            input_ids, attn, labels = tok_collate(batch)

            input_ids = input_ids.to(dev)
            attn = attn.to(dev)
            labels = labels.to(dev)

            feat = forward_features(input_ids, attn)
            logits = clf(feat.float())
            probs = torch.softmax(logits, dim=-1)
            p1 = probs[:, 1]

            y_true_all.extend(labels.detach().cpu().numpy().astype(int).tolist())
            p1_all.extend(p1.detach().cpu().numpy().astype(float).tolist())

    y_true = np.asarray(y_true_all, dtype=int)
    p1 = np.asarray(p1_all, dtype=float)

    print(
        f"[Val p1 stats] min={p1.min():.6f} max={p1.max():.6f} "
        f"mean={p1.mean():.6f} q10={np.quantile(p1,0.10):.6f} "
        f"q50={np.quantile(p1,0.50):.6f} q90={np.quantile(p1,0.90):.6f}"
    )

    candidates = set()

    for t in np.linspace(0.0, 1.0, 1001):
        candidates.add(float(t))

    vals = np.unique(p1)
    for v in vals:
        candidates.add(float(v))
        candidates.add(float(np.nextafter(v, -np.inf)))
        candidates.add(float(np.nextafter(v, np.inf)))

    if len(vals) > 1:
        mids = (vals[:-1] + vals[1:]) / 2.0
        for m in mids:
            candidates.add(float(m))

    best_t = 0.50
    best_bacc = -1.0
    best_f1 = -1.0

    for t in sorted(candidates):
        pred = (p1 >= t).astype(int)
        bacc = balanced_accuracy_score(y_true, pred)
        f1 = f1_score(y_true, pred, average="binary", zero_division=0)

        if (bacc > best_bacc) or (bacc == best_bacc and f1 > best_f1):
            best_bacc = bacc
            best_f1 = f1
            best_t = float(t)

    print(f"[Val threshold] best_t={best_t:.8f}, best_val_balacc={best_bacc:.4f}, best_val_f1={best_f1:.4f}")
    return best_t

steps_per_epoch = int(np.ceil(len(train_rows) / BATCH / ACCUM))

print(f"Train: micro-batch={BATCH}, accum={ACCUM}, eff={BATCH*ACCUM}, updates/epoch~{steps_per_epoch}, epochs={args.epochs}", flush=True)

torch.cuda.reset_peak_memory_stats()

t0 = time.time()
seen_samples = 0
train_tokens = 0

for ep in range(1, args.epochs + 1):
    model.train()
    clf.train()

    opt.zero_grad(set_to_none=True)

    running_loss = 0.0
    running_correct = 0
    running_total = 0
    step = 0

    batches = list(batch_iter(train_rows, BATCH, shuffle=True))

    for bi, batch in enumerate(batches, start=1):
        input_ids, attn, labels = tok_collate(batch)

        input_ids = input_ids.to(dev)
        attn = attn.to(dev)
        labels = labels.to(dev)

        feat = forward_features(input_ids, attn)
        logits = clf(feat.float())

        loss = loss_fn(logits, labels) / ACCUM
        loss.backward()

        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            running_correct += int((pred == labels).sum().item())
            running_total += int(labels.numel())
            running_loss += float(loss.item()) * ACCUM
            train_tokens += int(attn.sum().item())
            seen_samples += int(labels.numel())

        if bi % ACCUM == 0 or bi == len(batches):
            torch.nn.utils.clip_grad_norm_(clf.parameters(), args.clip_norm)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1

            acc_now = running_correct / max(running_total, 1)
            loss_now = running_loss / max(step, 1)

            print(f"Epoch {ep}/{args.epochs} Step {step}/{steps_per_epoch}  Loss {loss_now:.4f}  Acc {acc_now:.3f}", flush=True)

    val = eval_rows(val_rows, tag=f"VAL epoch {ep}", threshold=0.50, print_report=False)
    print(f"[Val] Epoch {ep} Accuracy={val['acc']:.3f} BalAcc={val['bacc']:.3f} F1={val['f1']:.3f}", flush=True)

t_train = time.time() - t0
train_sps = seen_samples / max(t_train, 1e-9)
vram_train = torch.cuda.max_memory_allocated() / 1024**3

print(f"[Tokens] Train tokens: {int(train_tokens)}")
print(f"[Timing] Total train time: {t_train:.2f}s  ({train_sps:.2f} samples/s over {seen_samples} samples)")
print(f"[VRAM] Peak train alloc: {vram_train:.2f} GB")

torch.cuda.reset_peak_memory_stats()

t_eval0 = time.time()

print("\n✅ BASELINE CLEAN finished training")

test_fixed = eval_rows(test_rows, tag="TEST @ threshold 0.50", threshold=0.50, print_report=True)

best_t = best_threshold_on_val()
test_best = eval_rows(test_rows, tag=f"TEST @ val_best_threshold {best_t:.8f}", threshold=best_t, print_report=True)

t_eval = time.time() - t_eval0
eval_sps = len(test_rows) / max(t_eval, 1e-9)
vram_eval = torch.cuda.max_memory_allocated() / 1024**3

print(f"[Tokens] Eval tokens: {int(test_fixed['tokens'])}")
print(f"[Timing] Eval time: {t_eval:.2f}s  ({eval_sps:.2f} samples/s)")
print(f"[VRAM] Peak eval alloc: {vram_eval:.2f} GB")

print("\n=== SUMMARY ===")
print(f"seed={SEED}")
print(f"test_acc_t050={test_fixed['acc']:.6f}")
print(f"test_balacc_t050={test_fixed['bacc']:.6f}")
print(f"test_f1_t050={test_fixed['f1']:.6f}")
print(f"test_roc_auc={test_fixed['roc']}")
print(f"test_pr_auc={test_fixed['prauc']}")
print(f"val_best_threshold={best_t:.8f}")
print(f"test_acc_bestt={test_best['acc']:.6f}")
print(f"test_balacc_bestt={test_best['bacc']:.6f}")
print(f"test_f1_bestt={test_best['f1']:.6f}")
