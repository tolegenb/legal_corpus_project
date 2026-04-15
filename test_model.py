import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Загружаем и обучаем заново
df = pd.read_csv("outputs/adilet_corpus_processed.csv",
                 encoding="utf-8-sig", sep=";")

def get_doc_type(doc_name):
    return "Кодекс" if "кодекс" in str(doc_name).lower() else "Закон"

df["doc_type"] = df["document"].apply(get_doc_type)
df = df.dropna(subset=["cleaned_content"])

X = df["cleaned_content"]
y = df["doc_type"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2),
                              min_df=2, sublinear_tf=True)
X_train_vec = vectorizer.fit_transform(X_train)
model = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
model.fit(X_train_vec, y_train)

# Проверяем своими текстами
test_texts = [
    # Явно Кодекс (уголовные формулировки)
    "наказывается лишением свободы на срок до пяти лет",
    "уголовная ответственность наступает с шестнадцати лет",
    "совершение преступления организованной группой",

    # Явно Закон (специфичные термины)
    "адвокат вправе запрашивать документы от государственных органов",
    "страховщик обязан выплатить страховое возмещение",
    "персональные данные субъекта подлежат защите",
]

print("─── Проверка модели ───")
for text in test_texts:
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    confidence = max(proba) * 100
    print(f"\nТекст:      {text}")
    print(f"Результат:  {pred} (уверенность {confidence:.1f}%)")