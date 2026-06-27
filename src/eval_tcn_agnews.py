import re, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

model_path = "./baseline_model"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(model_path)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ВАЖНО: грузим ровно тот же объект модели из train-скрипта.
# Если ты тренил в этом же процессе — можешь импортировать модель из train-скрипта.
# Если заново — перезапатчь TCN ТЕМ ЖЕ способом и подгрузи сохранённые веса TCN (см. шаг 2).

model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto")
model.eval()

def make_prompt(text):
    return f"""### Instruction:
К какой из 4 категорий относится эта новость?

0 - World
1 - Sports
2 - Business
3 - Sci/Tech

### Input:
{text}

### Response:
"""

def extract_label(text: str):
    # Ищем первую цифру 0..3 после "Response:"
    m = re.search(r"Response:\s*([0-3])", text)
    if m: return int(m.group(1))
    # fallback: ищем ключевые слова
    t = text.lower()
    if "sport" in t: return 1
    if "sci" in t or "tech" in t or "science" in t or "technology" in t: return 3
    if "world" in t or "international" in t: return 0
    if "business" in t or "market" in t or "stock" in t or "oil" in t: return 2
    return None

ds = load_dataset("ag_news", split="test[:200]")

correct, total = 0, 0
for ex in ds:
    prompt = make_prompt(ex["text"])
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=8, do_sample=False, temperature=0.0)
    resp = tokenizer.decode(out[0], skip_special_tokens=True)
    pred = extract_label(resp)
    if pred is not None:
        total += 1
        correct += int(pred == ex["label"])

print(f"Evaluated: {total}")
print(f"Accuracy: {correct/total:.3f}" if total else "No parsable predictions.")
