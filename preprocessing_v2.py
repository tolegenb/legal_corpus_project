"""
preprocessing_v2.py — Предобработка датасета adilet_corpus.csv
Вход:  outputs/adilet_corpus.csv
Выход: outputs/adilet_corpus_processed.csv
"""

import pandas as pd
import re
import pymorphy3 as pymorphy2

morph = pymorphy2.MorphAnalyzer()
print("[✓] pymorphy3 загружен")

# ─── Стоп-слова ───────────────────────────────────────────────────────────────
STOPWORDS = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а",
    "то", "все", "она", "так", "его", "но", "да", "ты", "к", "у", "же",
    "вы", "за", "бы", "по", "только", "ее", "мне", "было", "вот", "от",
    "меня", "еще", "нет", "о", "из", "ему", "теперь", "когда", "даже",
    "ну", "вдруг", "ли", "если", "уже", "или", "ни", "быть", "был", "него",
    "до", "вас", "нибудь", "опять", "уж", "вам", "ведь", "там", "потом",
    "себя", "ничего", "ей", "может", "они", "тут", "где", "есть", "надо",
    "ней", "для", "мы", "тебя", "их", "чем", "была", "сам", "чтоб", "без",
    "будто", "чего", "раз", "тоже", "себе", "под", "будет", "ж", "тогда",
    "кто", "этот", "того", "потому", "этого", "какой", "совсем", "ним",
    "здесь", "этом", "один", "почти", "мой", "тем", "чтобы", "нее", "сейчас",
    "были", "куда", "зачем", "всех", "никогда", "можно", "при", "наконец",
    "об", "другой", "хоть", "после", "над", "больше", "тот", "через",
    "эти", "нас", "про", "всего", "них", "какая", "много", "разве",
    "эту", "моя", "впрочем", "хорошо", "свою", "этой", "перед", "иногда",
    "лучше", "чуть", "том", "нельзя", "такой", "им", "более", "всегда",
    "конечно", "всю", "между", "также", "либо", "однако", "согласно",
    "является", "являются", "настоящий", "настоящего", "настоящем",
    "данный", "данного", "указанный", "порядке", "случае", "образом",
    "республики", "казахстан", "республика", "кодекс", "закон",
}


# ─── 1. Очистка текста ────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    # Убираем скобочные ссылки типа (статья 1), (пункт 2)
    text = re.sub(r'\([^)]{1,50}\)', ' ', text)
    # Убираем номера пунктов: "1.", "1)", "1-1)"
    text = re.sub(r'(?m)^\s*\d+[\-\d]*[\.\)]\s*', ' ', text)
    # Убираем даты
    text = re.sub(r'\d{2}\.\d{2}\.\d{4}', ' ', text)
    text = re.sub(r'\b\d{4}\s*г(ода?)?\b', ' ', text, flags=re.IGNORECASE)
    # Убираем номера документов
    text = re.sub(r'[№N]\s*[\d\w\-]+', ' ', text)
    # Убираем URL
    text = re.sub(r'https?://\S+', ' ', text)
    # Убираем всё кроме букв и пробелов
    text = re.sub(r'[^\wа-яёА-ЯЁ\s]', ' ', text)
    # Нормализация пробелов
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ─── 2. Токенизация ───────────────────────────────────────────────────────────
def tokenize(text: str) -> list:
    text = text.lower()
    tokens = re.findall(r'[а-яё]{2,}', text)
    return tokens


# ─── 3. Удаление стоп-слов ────────────────────────────────────────────────────
def remove_stopwords(tokens: list) -> list:
    return [t for t in tokens if t not in STOPWORDS]


# ─── 4. Лемматизация ─────────────────────────────────────────────────────────
def lemmatize(tokens: list) -> list:
    result = []
    for token in tokens:
        try:
            parsed = morph.parse(token)
            if parsed:
                result.append(parsed[0].normal_form)
            else:
                result.append(token)
        except Exception:
            result.append(token)
    return result


# ─── 5. Полный pipeline для одной строки ─────────────────────────────────────
def process_row(text: str) -> dict:
    cleaned   = clean_text(text)
    tokens    = tokenize(cleaned)
    filtered  = remove_stopwords(tokens)
    lemmas    = lemmatize(filtered)
    return {
        "cleaned_content":  cleaned,
        "tokens":           " ".join(tokens),
        "tokens_no_stop":   " ".join(filtered),
        "lemmas":           " ".join(lemmas),
        "token_count":      len(tokens),
        "lemma_count":      len(lemmas),
    }


# ─── Главная функция ──────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  ПРЕДОБРАБОТКА ДАТАСЕТА adilet_corpus.csv")
    print("=" * 60)

    # Загружаем датасет
    df = pd.read_csv("outputs/adilet_corpus.csv",
                     encoding="utf-8-sig", sep=";")
    print(f"\n[✓] Загружено строк: {len(df)}")
    print(f"    Колонки: {list(df.columns)}\n")

    # Применяем предобработку к колонке content
    print("Обработка текста...")
    results = []
    for i, row in df.iterrows():
        processed = process_row(str(row.get("content", "")))
        results.append(processed)
        if (i + 1) % 1000 == 0:
            print(f"  Обработано: {i+1}/{len(df)}")

# Добавляем новые колонки
    results_df = pd.DataFrame(results)
    df_final = pd.concat([df.reset_index(drop=True),
                          results_df.reset_index(drop=True)], axis=1)

    # Оставляем только нужные колонки
    df_final = df_final[[
        "link",
        "document",
        "section",
        "chapter",
        "article",
        "cleaned_content"
    ]]

    # Сохраняем
    output_path = "outputs/adilet_corpus_processed.csv"
    df_final.to_csv(output_path, index=False,
                    encoding="utf-8-sig", sep=";")

    print(f"\n[✓] Сохранён: {output_path}")

# Статистика
    print(f"\n{'='*60}")
    print(f"  СТАТИСТИКА")
    print(f"{'='*60}")
    print(f"  Всего фрагментов:       {len(df_final):,}")
    print(f"  Уникальных документов:  {df_final['document'].nunique()}")
    print(f"\n  Колонки итогового датасета:")
    for col in df_final.columns:
        print(f"    - {col}")
    print(f"{'='*60}")
    print(f"\n  Открой outputs/adilet_corpus_processed.csv в Excel!")


if __name__ == "__main__":
    main()
