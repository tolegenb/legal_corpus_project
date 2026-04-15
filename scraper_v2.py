import requests
from bs4 import BeautifulSoup
import re
import time
import pandas as pd
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def parse_adilet_document(url, doc_name):
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    }
    try:
        response = requests.get(url, headers=headers, verify=False, timeout=15)
        response.raise_for_status()
        response.encoding = 'utf-8'
    except Exception as e:
        print(f"  [ОШИБКА] {url}: {e}")
        return []

    soup = BeautifulSoup(response.text, 'html.parser')
    elements = soup.find_all(['h3', 'p'])

    parsed_data = []
    current_section = None
    current_chapter = None
    current_article = None

    re_section = re.compile(r'РАЗДЕЛ\s+\d+[.\s]+([^\n]+?)(?=Глава|$)', re.IGNORECASE)
    re_chapter = re.compile(r'Глава\s+\d+[.\s]+[^\n]+', re.IGNORECASE)
    re_article = re.compile(r'^(Статья|СТАТЬЯ)\s+\d+', re.IGNORECASE)

    for el in elements:
        text = el.get_text(strip=True)
        if not text:
            continue

        if el.name == 'h3':
            if re_article.match(text):
                current_article = text
                continue

            # Ищем раздел
            section_match = re_section.search(text)
            if section_match:
                # Берём всё до слова "Глава"
                chapter_split = re.split(r'(?=Глава\s+\d+)', text)
                current_section = chapter_split[0].strip()
                # Если в том же теге есть глава
                if len(chapter_split) > 1:
                    current_chapter = chapter_split[1].strip()
                current_article = None
                continue

            # Только глава без раздела
            chapter_match = re_chapter.search(text)
            if chapter_match:
                current_chapter = text.strip()
                current_article = None
                continue

        if current_article and el.name == 'p':
            parsed_data.append({
                'link':     url,
                'document': doc_name,
                'section':  current_section if current_section else 'Нет раздела',
                'chapter':  current_chapter if current_chapter else 'Нет главы',
                'article':  current_article,
                'content':  text
            })

    return parsed_data

# ── 25 документов с adilet.zan.kz ────────────────────────────────────────────
corpus_urls = [
    # Кодексы
    ("https://adilet.zan.kz/rus/docs/K1400000226", "Уголовный кодекс РК"),
    ("https://adilet.zan.kz/rus/docs/K1400000235", "Налоговый кодекс РК"),
    ("https://adilet.zan.kz/rus/docs/K1500000377", "Предпринимательский кодекс РК"),
    ("https://adilet.zan.kz/rus/docs/K1500000414", "Трудовой кодекс РК"),
    ("https://adilet.zan.kz/rus/docs/K950001000_", "Гражданский процессуальный кодекс РК"),

    # Законы
    ("https://adilet.zan.kz/rus/docs/Z1200000045", "Закон РК о государственных закупках"),
    ("https://adilet.zan.kz/rus/docs/Z1200000021", "Закон РК о микрофинансовой деятельности"),
    ("https://adilet.zan.kz/rus/docs/Z1400000269", "Закон РК о разрешениях и уведомлениях"),
    ("https://adilet.zan.kz/rus/docs/Z1100000407", "Закон РК о связи"),
    ("https://adilet.zan.kz/rus/docs/Z1600000480", "Закон РК об адвокатской деятельности"),
    ("https://adilet.zan.kz/rus/docs/Z1000000350", "Закон РК о недрах и недропользовании"),
    ("https://adilet.zan.kz/rus/docs/Z1100000411", "Закон РК о страховой деятельности"),
    ("https://adilet.zan.kz/rus/docs/Z0900000178", "Закон РК о государственном имуществе"),
    ("https://adilet.zan.kz/rus/docs/Z1500000418", "Закон РК об энергосбережении"),
    ("https://adilet.zan.kz/rus/docs/Z1500000423", "Закон РК о персональных данных"),

    # Постановления
    ("https://adilet.zan.kz/rus/docs/P2100000668", "Правила проведения государственного контроля"),
    ("https://adilet.zan.kz/rus/docs/P2200000109", "О минимальных стандартах социальных услуг"),
    ("https://adilet.zan.kz/rus/docs/P1900000980", "Правила лицензирования медицинской деятельности"),
    ("https://adilet.zan.kz/rus/docs/P2300000678", "Об утверждении санитарных правил"),
    ("https://adilet.zan.kz/rus/docs/P2100000333", "Правила приема в высшие учебные заведения"),
    ("https://adilet.zan.kz/rus/docs/P2200000789", "О государственной поддержке МСБ"),
    ("https://adilet.zan.kz/rus/docs/P2300000145", "О квалификационных требованиях к аудиторам"),
    ("https://adilet.zan.kz/rus/docs/P2100000528", "Правила технического регулирования"),
    ("https://adilet.zan.kz/rus/docs/P2000000679", "О мерах по развитию агропромышленного комплекса"),
    ("https://adilet.zan.kz/rus/docs/P1900000637", "Правила формирования тарифов"),
]


# ── Запуск парсинга ───────────────────────────────────────────────────────────
all_documents = []
total = len(corpus_urls)

print(f"Начало сбора данных ({total} документов)...\n")

for i, (url, name) in enumerate(corpus_urls, 1):
    print(f"[{i:>2}/{total}] Парсинг: {name}")
    doc_data = parse_adilet_document(url, name)
    all_documents.extend(doc_data)
    print(f"        -> Собрано фрагментов: {len(doc_data)}")
    time.sleep(1)

# ── Сохранение в CSV ──────────────────────────────────────────────────────────
df = pd.DataFrame(all_documents)

print(f"\nГотово. Всего фрагментов: {len(df)}")
print(f"Колонки: {list(df.columns)}")

OUTPUT_CSV = "outputs/adilet_corpus.csv"
df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig', sep=';')
print(f"Данные сохранены в: {OUTPUT_CSV}")

print("\nПервые 5 строк:")
print(df.head().to_string())
