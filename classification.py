"""
classification.py — Классификация правовых документов РК
Датасет: adilet_corpus_processed.csv (5027 строк, 8 документов)
Целевая переменная: doc_type (Кодекс / Закон)
Тип задачи: БИНАРНАЯ КЛАССИФИКАЦИЯ (2 класса)
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score)

# ─── 1. Загрузка датасета ─────────────────────────────────────────────────────
print("=" * 60)
print("  КЛАССИФИКАЦИЯ ПРАВОВЫХ ДОКУМЕНТОВ РК")
print("=" * 60)

df = pd.read_csv("outputs/adilet_corpus_processed.csv",
                 encoding="utf-8-sig", sep=";")

print(f"\n[✓] Загружено строк: {len(df)}")
print(f"    Колонки: {list(df.columns)}")

# ─── 2. Определяем целевую переменную ────────────────────────────────────────
print(f"\n─── Уникальные документы в датасете ───")
for doc in df["document"].unique():
    cnt = len(df[df["document"] == doc])
    print(f"    {doc:<45} {cnt:>5} строк")

def get_doc_type(doc_name: str) -> str:
    doc_name = str(doc_name).lower()
    if "кодекс" in doc_name:
        return "Кодекс"
    else:
        return "Закон"

df["doc_type"] = df["document"].apply(get_doc_type)

# ─── 3. Определение типа задачи ───────────────────────────────────────────────
n_classes = df["doc_type"].nunique()
classes   = df["doc_type"].unique().tolist()

print(f"\n─── Целевая переменная: doc_type ───")
print(df["doc_type"].value_counts().to_string())

print(f"\n─── Тип задачи ───")
print(f"    Количество классов: {n_classes}")
print(f"    Классы: {classes}")
print(f"    Тип: БИНАРНАЯ КЛАССИФИКАЦИЯ")
print(f"    Обоснование: в датасете 2 типа документов —")
print(f"    'Кодекс' (Уголовный, Налоговый, Гражданский процессуальный)")
print(f"    'Закон'  (о закупках, адвокатуре, недрах, страховании, данных)")
print(f"    Два класса — бинарная классификация")

# ─── 4. Подготовка данных ─────────────────────────────────────────────────────
print(f"\n─── Подготовка данных ───")

df = df.dropna(subset=["cleaned_content"])
df = df[df["cleaned_content"].str.strip() != ""]

X = df["cleaned_content"]
y = df["doc_type"]

print(f"    Записей после очистки: {len(df)}")
print(f"    Распределение классов:")
for cls, cnt in y.value_counts().items():
    pct = cnt / len(y) * 100
    print(f"      {cls:<15} {cnt:>5} ({pct:.1f}%)")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n    Train: {len(X_train)} строк (80%)")
print(f"    Test:  {len(X_test)} строк (20%)")

# ─── 5. Векторизация TF-IDF ───────────────────────────────────────────────────
print(f"\n─── Векторизация TF-IDF ───")

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)

print(f"    Размер матрицы Train: {X_train_vec.shape}")
print(f"    Размер матрицы Test:  {X_test_vec.shape}")
print(f"    Топ-15 признаков:")
print(f"    {vectorizer.get_feature_names_out()[:15].tolist()}")

# ─── 6. Обучение модели ───────────────────────────────────────────────────────
print(f"\n─── Обучение модели: Logistic Regression ───")

model = LogisticRegression(
    max_iter=1000,
    solver="lbfgs",
    C=1.0,
    random_state=42
)

model.fit(X_train_vec, y_train)
print("    [✓] Модель обучена!")

# ─── 7. Оценка результатов ────────────────────────────────────────────────────
print(f"\n─── Анализ результатов ───")

y_pred   = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n    Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

print(f"\n    Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print(f"    Confusion Matrix:")
cm    = confusion_matrix(y_test, y_pred, labels=model.classes_)
cm_df = pd.DataFrame(
    cm,
    index=[f"Факт: {c}"   for c in model.classes_],
    columns=[f"Пред: {c}" for c in model.classes_]
)
print(cm_df.to_string())

# ─── 8. Примеры предсказаний ──────────────────────────────────────────────────
print(f"\n─── Примеры предсказаний (10 строк) ───")
sample      = X_test.head(10).reset_index(drop=True)
sample_true = y_test.head(10).reset_index(drop=True)
sample_pred = model.predict(vectorizer.transform(sample))

for i in range(len(sample)):
    status = "✓" if sample_pred[i] == sample_true[i] else "✗"
    print(f"  [{status}] Факт: {sample_true[i]:<10} Пред: {sample_pred[i]:<10} | {sample[i][:60]}...")

# ─── 9. Итоговый вывод ────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"  ВЫВОД")
print(f"{'='*60}")
print(f"  Тип задачи:     Бинарная классификация (2 класса)")
print(f"  Классы:         Кодекс, Закон")
print(f"  Датасет:        {len(df)} фрагментов из 8 документов")
print(f"  Векторизация:   TF-IDF (5000 признаков, биграммы)")
print(f"  Модель:         Logistic Regression")
print(f"  Точность:       {accuracy*100:.2f}%")
if accuracy >= 0.90:
    print(f"  Оценка:         Отличная точность!")
elif accuracy >= 0.75:
    print(f"  Оценка:         Хорошая точность")
else:
    print(f"  Оценка:         Модель требует улучшения")
print(f"{'='*60}")
