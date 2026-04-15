"""
preprocessing.py — Предобработка скачанных правовых документов
Вход:  corpus/*.txt
Выход: processed/*.json  +  outputs/legal_corpus_dataset.csv
"""

import os
import re
import json
import pandas as pd
from pathlib import Path

# ─── Попытка загрузить опциональные библиотеки ────────────────────────────────
try:
    import pymorphy3 as pymorphy2
    morph = pymorphy2.MorphAnalyzer()
    USE_LEMMATIZATION = True
    print("[✓] pymorphy2 загружен — лемматизация включена")
except ImportError:
    USE_LEMMATIZATION = False
    print("[!] pymorphy2 не найден — лемматизация отключена")
    print("    Установи: pip install pymorphy2")

# ─── Настройки ───────────────────────────────────────────────────────────────

CORPUS_DIR    = Path("corpus")
PROCESSED_DIR = Path("processed")
OUTPUT_DIR    = Path("outputs")

for d in [PROCESSED_DIR, OUTPUT_DIR]:
    d.mkdir(exist_ok=True)

# ─── Стоп-слова (русский + казахский) ────────────────────────────────────────

STOPWORDS_RU = {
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
    "два", "об", "другой", "хоть", "после", "над", "больше", "тот", "через",
    "эти", "нас", "про", "всего", "них", "какая", "много", "разве", "три",
    "эту", "моя", "впрочем", "хорошо", "свою", "этой", "перед", "иногда",
    "лучше", "чуть", "том", "нельзя", "такой", "им", "более", "всегда",
    "конечно", "всю", "между",
    # Юридические служебные слова
    "настоящий", "настоящего", "настоящем", "настоящее", "настоящей",
    "данный", "данного", "данном", "указанный", "указанного",
    "является", "являются", "являлся", "согласно", "порядке", "порядок",
    "случае", "случаях", "образом", "также", "кроме", "однако", "либо",
    "при", "об", "про", "над", "под", "между", "через", "вследствие",
}

STOPWORDS_KAZ = {
    "және", "мен", "де", "да", "бойынша", "туралы", "үшін", "деген",
    "сәйкес", "оның", "осы", "ол", "бұл", "сол", "олар", "біз", "сіз",
    "не", "немесе", "егер", "кейін", "дейін", "бастап", "жылғы", "ішінде",
    "болып", "деп", "мынадай", "мазмұндағы", "алып", "болады", "болса",
    "бар", "жоқ", "оған", "оны", "оларға", "оларды", "оларының",
}

ALL_STOPWORDS = STOPWORDS_RU | STOPWORDS_KAZ


# ─── 1. Очистка текста ────────────────────────────────────────────────────────

def clean_text(raw_text: str) -> str:
    """
    Очищает сырой текст документа:
    - убирает блок метаданных (=== МЕТАДАННЫЕ ===)
    - убирает HTML-артефакты, лишние символы, повторяющиеся пробелы
    """
    # Убираем блок метаданных
    text = re.sub(r"=== МЕТАДАННЫЕ ===.*?=================", "", raw_text, flags=re.DOTALL)

    # Убираем номера статей и пунктов: "Статья 1.", "1)", "1.1.", "п. 1"
    text = re.sub(r"\b(статья|глава|раздел|параграф)\s*\d+[\.\d]*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"(?m)^\s*\d+[\.\)]\s*", "", text)
    text = re.sub(r"\bп\.\s*\d+", "", text)

    # Убираем даты: "от 12 мая 2023 года", "2024 г.", "01.01.2024"
    text = re.sub(r"\b\d{2}\.\d{2}\.\d{4}\b", "", text)
    text = re.sub(r"\b\d{4}\s*г(?:ода?)?\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\b\d{1,2}\s+(?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)\s+\d{4}\b", "", text, flags=re.IGNORECASE)

    # Убираем номера документов: "№ 123-IV", "N 456"
    text = re.sub(r"[№N]\s*[\d\w\-–]+", "", text)

    # Убираем URL и email
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)

    # Убираем спецсимволы, оставляем буквы, цифры, базовую пунктуацию
    # Поддержка: кириллица, казахские буквы (ә ғ қ ң ө ұ ү һ і)
    text = re.sub(r"[^\wәғқңөұүһіӘҒҚҢӨҰҮҺІ\s\.\,\-]", " ", text)

    # Нормализация пробелов
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()

    return text


# ─── 2. Токенизация ───────────────────────────────────────────────────────────

def tokenize(text: str) -> list:
    """
    Разбивает текст на токены (слова >= 2 символа).
    Работает для русского и казахского языков.
    """
    text = text.lower()
    # Паттерн: слова из кириллицы и казахских символов, мин. 2 буквы
    tokens = re.findall(
        r"[а-яёәғқңөұүһіa-z][а-яёәғқңөұүһіa-z]{1,}",
        text
    )
    return tokens


# ─── 3. Удаление стоп-слов ────────────────────────────────────────────────────

def remove_stopwords(tokens: list) -> list:
    return [t for t in tokens if t not in ALL_STOPWORDS]


# ─── 4. Лемматизация (опционально) ───────────────────────────────────────────

def lemmatize(tokens: list) -> list:
    """
    Приводит слова к нормальной форме через pymorphy2.
    Работает только для русских слов; казахские пропускаются как есть.
    """
    if not USE_LEMMATIZATION:
        return tokens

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


# ─── 5. Читаем метаданные из файла ───────────────────────────────────────────

def read_metadata(raw_text: str) -> dict:
    """Извлекает doc_id, doc_type, title из блока метаданных."""
    meta = {"doc_id": "", "doc_type": "", "title": "", "url": ""}
    for line in raw_text.split("\n"):
        for key in meta:
            if line.strip().startswith(f"{key}:"):
                meta[key] = line.split(":", 1)[1].strip()
    return meta


# ─── 6. Обработка одного файла ───────────────────────────────────────────────

def process_file(filepath: Path) -> dict:
    """Полный pipeline для одного .txt документа."""
    raw_text = filepath.read_text(encoding="utf-8")
    meta     = read_metadata(raw_text)

    cleaned  = clean_text(raw_text)
    tokens   = tokenize(cleaned)
    filtered = remove_stopwords(tokens)
    lemmas   = lemmatize(filtered)

    unique_tokens = list(set(lemmas))

    return {
        # Метаданные
        "doc_id":          meta["doc_id"] or filepath.stem,
        "doc_type":        meta["doc_type"],
        "title":           meta["title"],
        "url":             meta["url"],
        "filename":        filepath.name,
        # Статистика
        "raw_length":      len(raw_text),
        "clean_length":    len(cleaned),
        "token_count":     len(tokens),
        "filtered_count":  len(filtered),
        "lemma_count":     len(lemmas),
        "unique_tokens":   len(unique_tokens),
        # Тексты
        "cleaned_text":    cleaned,
        "tokens":          tokens,
        "tokens_no_stop":  filtered,
        "lemmas":          lemmas,
        "lemmas_joined":   " ".join(lemmas),   # строка для ML (TF-IDF и т.п.)
    }


# ─── 7. Главная функция ───────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  ПРЕДОБРАБОТКА ПРАВОВЫХ ДОКУМЕНТОВ")
    print("=" * 60)

    txt_files = sorted(CORPUS_DIR.glob("*.txt"))
    # Исключаем лог-файл
    txt_files = [f for f in txt_files if f.name != "download_log.json"]

    if not txt_files:
        print(f"\n[!] Файлы не найдены в папке '{CORPUS_DIR}/'")
        print("    Сначала запусти scraper.py")
        return

    print(f"\nНайдено файлов: {len(txt_files)}\n")

    all_docs = []

    for i, filepath in enumerate(txt_files, start=1):
        print(f"[{i:>2}/{len(txt_files)}] Обрабатываем: {filepath.name}")
        doc = process_file(filepath)

        print(f"       {doc['token_count']:>5} токенов "
              f"→ {doc['filtered_count']:>5} после фильтра "
              f"→ {doc['lemma_count']:>5} лемм "
              f"| {doc['unique_tokens']} уникальных")

        # Сохраняем полный JSON каждого документа
        out_json = PROCESSED_DIR / filepath.stem + ".json" \
            if False else PROCESSED_DIR / (filepath.stem + ".json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=2)

        all_docs.append(doc)

    # ── Собираем датасет CSV ──────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print("  Создание датасета CSV...")

    df = pd.DataFrame([{
        "doc_id":         d["doc_id"],
        "doc_type":       d["doc_type"],
        "title":          d["title"],
        "url":            d["url"],
        "filename":       d["filename"],
        "token_count":    d["token_count"],
        "filtered_count": d["filtered_count"],
        "lemma_count":    d["lemma_count"],
        "unique_tokens":  d["unique_tokens"],
        "cleaned_text":   d["cleaned_text"],
        "lemmas_joined":  d["lemmas_joined"],
    } for d in all_docs])

    csv_path = OUTPUT_DIR / "legal_corpus_dataset.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[✓] CSV сохранён: {csv_path}")

    # ── Статистика ────────────────────────────────────────────────────────
    total_tokens   = df["token_count"].sum()
    total_lemmas   = df["lemma_count"].sum()
    total_filtered = df["filtered_count"].sum()

    print(f"\n{'='*60}")
    print(f"  СТАТИСТИКА КОРПУСА")
    print(f"{'='*60}")
    print(f"  Документов:             {len(df)}")
    print(f"  Всего токенов:          {total_tokens:,}")
    print(f"  После удаления стоп.:   {total_filtered:,} "
          f"(-{100*(total_tokens-total_filtered)/max(total_tokens,1):.1f}%)")
    print(f"  Лемм итого:             {total_lemmas:,}")
    print(f"  Среднее лемм/документ:  {int(total_lemmas/max(len(df),1)):,}")
    print(f"\n  Разбивка по типам:")
    for doc_type, group in df.groupby("doc_type"):
        print(f"    {doc_type:<20} {len(group)} документов")
    print(f"{'='*60}")
    print(f"\n  Результаты сохранены в:")
    print(f"    processed/   — JSON каждого документа")
    print(f"    {csv_path}   — итоговый датасет")


if __name__ == "__main__":
    main()
