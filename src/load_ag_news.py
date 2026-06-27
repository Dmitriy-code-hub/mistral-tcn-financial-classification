from datasets import load_dataset

# Загружаем датасет
dataset = load_dataset("ag_news")

# Проверка структуры
print(dataset)

# Примеры
for example in dataset["train"].select(range(5)):
    print(example)
