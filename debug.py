from bs4 import BeautifulSoup

with open("page.html", encoding="utf-8") as f:
    soup = BeautifulSoup(f, 'html.parser')

elements = soup.find_all('h3')
for el in elements[:30]:
    text = el.get_text(strip=True)
    if 'ГЛАВА' in text.upper() or 'Глава' in text:
        print(repr(text[:150]))