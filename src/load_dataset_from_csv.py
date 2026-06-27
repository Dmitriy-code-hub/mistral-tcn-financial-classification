from datasets import load_dataset

# Загружаем CSV с Hugging Face напрямую
dataset = load_dataset(
    "csv",
    data_files="https://huggingface.co/datasets/zeroshot/financial_phrasebank/resolve/main/sentences_allagree.csv"
)

print(dataset)
print(dataset["train"][0])
