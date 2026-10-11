"""Run the same price fallback as the server, without loading RAG/CLIP."""
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))
load_dotenv(BASE_DIR / ".env", encoding="utf-8-sig")

from PricePrediction.price_suggestion import suggest_web_range


def main():
    name = " ".join(sys.argv[1:]).strip() or input("Tên sản phẩm: ").strip()
    if not name or len(name) > 200:
        raise SystemExit("Tên sản phẩm phải có từ 1 đến 200 ký tự.")
    started = time.perf_counter()
    result = suggest_web_range(name, "standalone_test")
    print("THỜI GIAN:", round(time.perf_counter() - started, 2), "giây")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
