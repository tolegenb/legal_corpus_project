"""
scraper.py — Скачивает 25 правовых документов с adilet.zan.kz
Сохраняет каждый документ как .txt в папку corpus/
"""

import requests
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
from bs4 import BeautifulSoup
import time
import os
import json
from pathlib import Path

# ─── Настройки ───────────────────────────────────────────────────────────────

OUTPUT_DIR = Path("corpus")
OUTPUT_DIR.mkdir(exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ru-RU,ru;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

DELAY_SECONDS = 2  # пауза между запросами (чтобы не заблокировали)

# ─── 25 документов с adilet.zan.kz ───────────────────────────────────────────
# Формат: (doc_id, тип, название)
DOCUMENTS = [
    # Кодексы (5 шт.)
    ("K1500000414", "Кодекс",  "Трудовой кодекс РК"),
    ("K1400000235", "Кодекс",  "Налоговый кодекс РК"),
    ("K950001000_", "Кодекс",  "Гражданский процессуальный кодекс РК"),
    ("K1400000226", "Кодекс",  "Уголовный кодекс РК"),
    ("K1500000377", "Кодекс",  "Предпринимательский кодекс РК"),

    # Законы (10 шт.)
    ("Z1200000045", "Закон",   "О государственных закупках"),
    ("Z1200000021", "Закон",   "О микрофинансовой деятельности"),
    ("Z1400000269", "Закон",   "О разрешениях и уведомлениях"),
    ("Z1100000407", "Закон",   "О связи"),
    ("Z1600000480", "Закон",   "Об адвокатской деятельности"),
    ("Z1400000000", "Закон",   "О банках и банковской деятельности"),
    ("Z1100000411", "Закон",   "О страховой деятельности"),
    ("Z0900000178", "Закон",   "О государственном имуществе"),
    ("Z1000000350", "Закон",   "О недрах и недропользовании"),
    ("Z1500000418", "Закон",   "Об энергосбережении"),

    # Подзаконные НПА (10 шт.)
    ("P2100000668", "Постановление", "Правила проведения государственного контроля"),
    ("P2200000109", "Постановление", "О минимальных стандартах социальных услуг"),
    ("P1900000980", "Постановление", "Правила лицензирования медицинской деятельности"),
    ("P2300000678", "Постановление", "Об утверждении санитарных правил"),
    ("P2100000333", "Постановление", "Правила приема в высшие учебные заведения"),
    ("P2200000789", "Постановление", "О государственной поддержке МСБ"),
    ("P2300000145", "Постановление", "О квалификационных требованиях к аудиторам"),
    ("P2100000528", "Постановление", "Правила технического регулирования"),
    ("P2000000679", "Постановление", "О мерах по развитию агропромышленного комплекса"),
    ("P1900000637", "Постановление", "Правила формирования тарифов"),
]

BASE_URL = "https://adilet.zan.kz/rus/docs/{doc_id}"


# ─── Функции ──────────────────────────────────────────────────────────────────

def fetch_document(doc_id: str) -> str | None:
    """Скачивает HTML страницу документа и возвращает текст."""
    url = BASE_URL.format(doc_id=doc_id)
    try:
        response = requests.get(url, headers=HEADERS, timeout=15, verify=False)
        response.raise_for_status()
        return response.text
    except requests.RequestException as e:
        print(f"  [ОШИБКА] {doc_id}: {e}")
        return None


def parse_document(html: str, title: str) -> str:
    """Извлекает основной текст документа из HTML."""
    soup = BeautifulSoup(html, "html.parser")

    # Основной контент на adilet.zan.kz обычно в этих тегах
    content_selectors = [
        {"class": "document"},
        {"class": "doc-content"},
        {"class": "content"},
        {"id": "document"},
        {"id": "content"},
    ]

    text = ""
    for selector in content_selectors:
        block = soup.find("div", selector)
        if block:
            text = block.get_text(separator="\n")
            break

    # Если не нашли блок — берём весь body
    if not text:
        body = soup.find("body")
        if body:
            # Убираем навигацию, хедеры, футеры
            for tag in body.find_all(["nav", "header", "footer", "script", "style"]):
                tag.decompose()
            text = body.get_text(separator="\n")

    return text.strip() if text else ""


def save_document(doc_id: str, doc_type: str, title: str, text: str) -> Path:
    """Сохраняет документ в corpus/ с метаданными в начале файла."""
    safe_title = title[:50].replace("/", "-").replace("\\", "-")
    filename = f"{doc_id}_{safe_title}.txt"
    filepath = OUTPUT_DIR / filename

    content = f"""=== МЕТАДАННЫЕ ===
doc_id:    {doc_id}
doc_type:  {doc_type}
title:     {title}
url:       {BASE_URL.format(doc_id=doc_id)}
=================

{text}
"""
    filepath.write_text(content, encoding="utf-8")
    return filepath


# ─── Главная функция ──────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  СКАЧИВАНИЕ ПРАВОВЫХ ДОКУМЕНТОВ с adilet.zan.kz")
    print("=" * 60)

    results = []
    success = 0
    failed  = 0

    for i, (doc_id, doc_type, title) in enumerate(DOCUMENTS, start=1):
        print(f"\n[{i:>2}/25] {doc_type}: {title}")
        print(f"        URL: {BASE_URL.format(doc_id=doc_id)}")

        html = fetch_document(doc_id)

        if html:
            text = parse_document(html, title)
            if len(text) > 200:  # минимальная проверка — текст не пустой
                filepath = save_document(doc_id, doc_type, title, text)
                char_count = len(text)
                print(f"        [✓] Сохранён: {filepath.name} ({char_count:,} символов)")
                results.append({
                    "doc_id":    doc_id,
                    "doc_type":  doc_type,
                    "title":     title,
                    "filename":  filepath.name,
                    "char_count": char_count,
                    "status":    "ok"
                })
                success += 1
            else:
                print(f"        [!] Текст слишком короткий ({len(text)} симв.) — пропуск")
                results.append({"doc_id": doc_id, "title": title, "status": "empty"})
                failed += 1
        else:
            results.append({"doc_id": doc_id, "title": title, "status": "error"})
            failed += 1

        # Пауза между запросами
        if i < len(DOCUMENTS):
            time.sleep(DELAY_SECONDS)

    # Сохраняем лог результатов
    log_path = OUTPUT_DIR / "download_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print(f"  ИТОГО: ✓ {success} скачано, ✗ {failed} ошибок")
    print(f"  Лог: {log_path}")
    print("=" * 60)
    print("\n  Следующий шаг: запусти preprocessing.py")


if __name__ == "__main__":
    main()
