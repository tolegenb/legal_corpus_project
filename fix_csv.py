import pandas as pd

df = pd.read_csv("outputs/legal_corpus_dataset.csv", encoding="utf-8-sig")

# Оставляем только нужные колонки для красивой таблицы
df_clean = df[[
    "doc_id",
    "doc_type", 
    "title",
    "token_count",
    "filtered_count",
    "lemma_count",
    "unique_tokens",
]].copy()

df_clean.columns = [
    "ID документа",
    "Тип",
    "Название",
    "Токенов",
    "После фильтра",
    "Лемм",
    "Уникальных",
]

# Сохраняем с точкой с запятой — Excel в СНГ открывает правильно
df_clean.to_csv("outputs/dataset_excel.csv", index=False, encoding="utf-8-sig", sep=";")
print("Готово! Открой outputs/dataset_excel.csv в Excel")