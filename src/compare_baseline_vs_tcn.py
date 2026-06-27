# compare_baseline_vs_tcn.py
import re, torch, gc
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from tcn import TemporalConvNet

MODEL_PATH = "./baseline_model"
N = 200        # сколько примеров из test взять для сравнения (можно увеличить)
MAX_LEN = 128  # ограничим вход

PROMPT_TMPL = """### Instruction:
К какой из 4 категорий относится эта новость?
0 - World
1 - Sports
2 - Business
3 - Sci/Tech
Ответь одной цифрой (0-3) без пояснений.

### Input:
{txt}

### Response:
"""

def make_inputs(tok, text, device):
    s = PROMPT_TMPL.format(txt=text)
    return tok(s, return_tensors="pt", truncation=True, padding=True, max_length=MAX_LEN).to(device)

def parse_digit(out_text: str) -> int:
    # берём то, что модель напечатала после "### Response:"
    part = out_text.split("### Response:")[-1]
    m = re.search(r"[0-3]", part)
    return int(m.group(0)) if m else -1  # -1 = не распознано

def eval_one(model, tok, split="test[:{}]".format(N)):
    d = load_dataset("ag_news", split=split)
    ok = 0
    for ex in d:
        inp = make_inputs(tok, ex["text"], next(model.parameters()).device)
        with torch.inference_mode():
            out = model.generate(**inp, max_new_tokens=2, do_sample=False, num_beams=1)
        txt = tok.decode(out[0], skip_special_tokens=True)
        pred = parse_digit(txt)
        ok += int(pred == ex["label"])
    return ok, len(d)

def load_baseline():
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True,
                             bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, quantization_config=bnb, device_map="auto")
    model.config.pad_token_id = tok.pad_token_id
    return tok, model

def load_tcn_patched():
    tok, model = load_baseline()
    hidden = model.config.hidden_size
    inter  = min(512, getattr(model.config, "intermediate_size", hidden))
    # ВАЖНО: вызывать TCN позиционно: (input_size, channels_list, kernel, dropout)
    tcn = TemporalConvNet(hidden, [inter, hidden], 2, 0.05)
    dev = next(model.model.layers[0].parameters()).device
    tcn = tcn.to(dev).to(torch.float16)
    model.model.layers[0].mlp = tcn
    return tok, model

def cleanup(model):
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

if __name__ == "__main__":
    print("→ Оцениваем BASELINE …")
    tok, m = load_baseline()
    good, total = eval_one(m, tok)
    print(f"BASELINE: {good}/{total} = {good/total:.3f}")
    cleanup(m)

    print("→ Оцениваем TCN-патч …")
    tok, m = load_tcn_patched()
    good, total = eval_one(m, tok)
    print(f"TCN: {good}/{total} = {good/total:.3f}")
    cleanup(m)
