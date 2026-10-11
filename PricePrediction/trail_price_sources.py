import re
import time
import unicodedata
from collections import deque
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "price_source_trial"
ROOT = "https://khuyennonghanoi.gov.vn"
SEEDS = [
    ROOT + "/vi/bai-viet/ban-tin-danh-gia-thi-truong-nong-san-so-33-nam-2025",
    ROOT + "/vi/bai-viet/ban-tin-danh-gia-thi-truong-nong-san-so-14-nam-2026",
]
MAX_ARTICLES = 20

ALIASES = {
    "Dưa leo": ["dưa chuột"],
    "Cải thìa": ["cải chíp"],
    "Rau mồng tơi": ["rau mùng tơi"],
    "Cá lóc": ["cá quả"],
    "Nghêu": ["ngao"],
    "Thịt ba chỉ": ["thịt lợn ba chỉ"],
    "Nạc thăn": ["thịt lợn nạc thăn"],
    "Thăn bò": ["thịt bò thăn"],
}

def normalize(text):
    text = unicodedata.normalize("NFC", text).casefold().replace("đ", "d")
    return "".join(
        char for char in unicodedata.normalize("NFD", text)
        if not unicodedata.combining(char)
    )


class ArticleParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.started = False
        self.stopped = False
        self.skip = 0
        self.parts = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a" and attrs.get("href"):
            self.links.append(attrs["href"])
        if tag in ("script", "style"):
            self.skip += 1
        if tag == "h1" and not self.stopped:
            self.started = True
        if self.started and tag in ("p", "div", "br", "li", "h1", "h2", "h3"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip = max(0, self.skip - 1)
        if self.started and tag in ("p", "div", "li", "h1", "h2", "h3"):
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.started or self.stopped or self.skip:
            return
        text = " ".join(data.split())
        if normalize(text) in ("binh luan", "cung chuyen muc", "tin doc nhieu"):
            self.stopped = True
            return
        if text:
            self.parts.append(text + " ")

    def article_text(self):
        return "\n".join(
            " ".join(line.split())
            for line in "".join(self.parts).splitlines()
            if line.strip()
        )


NUMBER = r"\d{1,3}(?:[.,]\d{3})+"
PRICE = re.compile(
    rf"(?P<low>{NUMBER})\s*(?:[-–—]\s*(?P<high>{NUMBER}))?"
    r"\s*(?:đồng|vnđ|đ)\s*/\s*(?P<unit>kg|mớ|bó|quả|củ)\b",
    re.I,
)


def price_value(value):
    return int(value.replace(".", "").replace(",", ""))


def find_mentions(text, name):
    normalized = unicodedata.normalize("NFC", text).casefold()
    mentions = []

    for alias in [name] + ALIASES.get(name, []):
        word = unicodedata.normalize("NFC", alias).casefold()
        pattern = r"(?<!\w)" + re.escape(word) + r"(?!\w)"

        mentions.extend(
            (match.start(), match.end(), alias)
            for match in re.finditer(pattern, normalized)
        )

    return sorted(set(mentions))

def extract_candidates(article, products):
    records = []
    for line in article["text"].splitlines():
        previous_end = 0
        for match in PRICE.finditer(line):
            prefix = line[previous_end:match.start()]
            previous_end = match.end()

            for product in products:
                mentions = find_mentions(prefix, product)
                if not mentions:
                    continue

                low = price_value(match["low"])
                high = price_value(match["high"]) if match["high"] else low
                if high < low:
                    continue

                records.append({
                    "product_name": product,
                    "source_name_match": mentions[-1][2],
                    "published_date": article["published_date"],
                    "region_scope": "Hà Nội — cần đối chiếu đoạn nguồn",
                    "unit": match["unit"].casefold(),
                    "price_low": low,
                    "price_high": high,
                    "review_status": "needs_review",
                    "source_excerpt": line,
                    "source_url": article["url"],
                })
    return records


def main():
    products = sorted(
        pd.read_csv(BASE / "market_prices.csv", encoding="utf-8-sig")
        ["product_name"].dropna().unique()
    )

    queue = deque(SEEDS)
    scheduled = set(SEEDS)
    articles, failures, candidates = [], [], []

    session = requests.Session()
    session.headers["User-Agent"] = "AgriTech research price-source trial"

    for_index = 0
    while queue and for_index < MAX_ARTICLES:
        url = queue.popleft()
        for_index += 1
        print(f"[{for_index}/{MAX_ARTICLES}] {url}", flush=True)

        try:
            response = session.get(url, timeout=(10, 35))
            response.raise_for_status()

            parser = ArticleParser()
            parser.feed(response.content.decode("utf-8-sig"))
            text = parser.article_text()
            if len(text) < 150:
                raise ValueError(
                    "Không lấy được nội dung bài; cần kiểm tra HTML."
                )

            # Lấy ngày dưới tiêu đề, không lấy ngày đầu trang website.
            date = re.search(r"\b(\d{2}/\d{2}/\d{4})\b", text[:700])
            if not date:
                raise ValueError("Không xác định được ngày đăng bài.")

            published = (
                datetime.strptime(date[1], "%d/%m/%Y")
                .date().isoformat()
            )
            article = {
                "url": url,
                "published_date": published,
                "text": text,
            }
            articles.append(article)
            candidates.extend(extract_candidates(article, products))

            # Tìm thêm bản tin trong các liên kết cùng website.
            for href in parser.links:
                link = urljoin(url, href).split("#")[0].split("?")[0]
                if urlparse(link).hostname != urlparse(ROOT).hostname:
                    continue
                if not any(slug in link for slug in (
                    "/ban-tin-danh-gia-thi-truong-nong-san-so-",
                    "/danh-gia-thi-truong-so-",
                )):
                    continue
                if link not in scheduled:
                    scheduled.add(link)
                    queue.append(link)

        except (
            requests.RequestException,
            ValueError,
            UnicodeError,
        ) as exc:
            failures.append({"url": url, "error": str(exc)})
            print("  KHÔNG LẤY ĐƯỢC:", exc)

        time.sleep(1)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        articles, columns=["url", "published_date", "text"]
    ).to_csv(
        OUTPUT / "articles.csv",
        index=False,
        encoding="utf-8-sig",
    )

    candidate_columns = [
        "product_name", "source_name_match", "published_date",
        "region_scope", "unit", "price_low", "price_high",
        "review_status", "source_excerpt", "source_url",
    ]
    values = pd.DataFrame(
        candidates, columns=candidate_columns
    ).drop_duplicates()
    values.to_csv(
        OUTPUT / "price_candidates.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(failures, columns=["url", "error"]).to_csv(
        OUTPUT / "fetch_errors.csv",
        index=False,
        encoding="utf-8-sig",
    )

    coverage = []
    for product in products:
        rows = values[values["product_name"] == product]
        mentioned = sum(
            bool(find_mentions(a["text"], product))
            for a in articles
        )
        status = (
            "Có giá ứng viên, cần duyệt" if len(rows)
            else "Chỉ thấy tên, chưa trích được giá" if mentioned
            else "Chưa thấy trong các bài đã lấy"
        )
        coverage.append({
            "product_name": product,
            "status": status,
            "articles_mentioning_name_or_alias": mentioned,
            "articles_with_price_candidates": rows["source_url"].nunique(),
            "candidate_rows": len(rows),
            "units_found": ", ".join(sorted(rows["unit"].unique())),
            "confirmed_usable_rows": 0,
        })

    report = pd.DataFrame(coverage)
    report.to_csv(
        OUTPUT / "coverage.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(f"\nBài lấy được: {len(articles)}; bài lỗi: {len(failures)}")
    print(report["status"].value_counts().to_string())
    print(f"\nKết quả: {OUTPUT}")
    print("Mọi giá là ứng viên cần duyệt, chưa được dùng huấn luyện.")
    print("Không tìm thấy trong mẫu thử không có nghĩa nguồn hoàn toàn không có.")

    if not articles:
        print("Không đánh giá được độ bao phủ vì chưa lấy được bài nào.")


if __name__ == "__main__":
    main()