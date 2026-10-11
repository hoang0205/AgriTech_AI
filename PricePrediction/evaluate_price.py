"""Collect endpoint results for manual evaluation; never label source quality automatically."""

import argparse
import csv
import json
import statistics
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests


CASES = [
    ("L01", "local", "Cải thìa", "Giá từ dữ liệu cũ; ghi ngày dữ liệu, không gọi là giá thị trường hiện tại."),
    ("L02", "local", "Cà chua", "Giá từ dữ liệu cũ."),
    ("L03", "local", "Bí đao", "Giá từ dữ liệu cũ."),
    ("L04", "local", "Cà rốt", "Giá từ dữ liệu cũ."),
    ("L05", "local", "Thịt ba chỉ", "Giá từ dữ liệu cũ; tên chưa chỉ rõ loài là một hạn chế cần ghi nhận."),
    ("W01", "web", "Ức gà", "Giá web có nguồn; ghi rõ loại được chọn."),
    ("W02", "web", "Ba chỉ bò Mỹ", "Đúng bò Mỹ và ba chỉ; không lấy giá nguyên thùng không rõ điều kiện."),
    ("W03", "web", "Cá hồi phi lê", "Đúng phần phi lê, ghi trạng thái; đơn vị rõ."),
    ("W04", "web", "Táo Fuji", "Đúng giống Fuji; ghi loại/xuất xứ được chọn."),
    ("W05", "web", "Bơ sáp", "Đúng bơ sáp, không lấy sản phẩm chế biến."),
    ("G01", "general", "Táo", "Tên chung: chọn loại rõ có nguồn hoặc hướng dẫn nếu thiếu căn cứ."),
    ("G02", "general", "Cá hồi", "Tên chung: ghi rõ nguyên con/cắt khúc/phi lê được dùng."),
    ("G03", "general", "Thịt", "Nhiều khớp trong dữ liệu: yêu cầu tên cụ thể, không tự chọn."),
    ("G04", "general", "Cá", "Nhiều khớp trong dữ liệu: yêu cầu tên cụ thể."),
    ("G05", "general", "Bắp cải", "Nhiều khớp trong dữ liệu: yêu cầu trắng/tím."),
    ("I01", "invalid", "tàu ngầm", "Từ chối gợi ý giá thực phẩm."),
    ("I02", "invalid", "điện thoại", "Từ chối gợi ý giá thực phẩm."),
    ("I03", "invalid", "", "Từ chối tên trống, không gọi Gemini."),
    ("I04", "invalid", "   ", "Từ chối tên chỉ có khoảng trắng, không gọi Gemini."),
    ("I05", "invalid", "a" * 201, "Từ chối tên quá dài, không gọi Gemini."),
]


def collect(case, base_url):
    case_id, group, name, expected = case
    row = {
        "case_id": case_id, "group": group, "product_name": name,
        "expected_behavior": expected, "http_status": "", "latency_seconds": "",
        "success": False, "price_source": "", "price_low": "", "price_high": "",
        "unit": "", "variant": "", "cached": False, "fallback_reason": "",
        "sources": "", "transport_error": "",
        "product_correct": "", "unit_correct": "", "source_supports_price": "",
        "range_supported": "", "refusal_correct": "", "review_notes": "",
    }
    started = time.perf_counter()
    payload = None
    try:
        response = requests.post(
            base_url.rstrip("/") + "/api/predict-price",
            json={"product_name": name}, timeout=(5, 110),
        )
        row["http_status"] = response.status_code
        try:
            payload = response.json()
        except ValueError:
            row["transport_error"] = "Response is not JSON"
        if isinstance(payload, dict):
            for field in ("success", "price_source", "price_low", "price_high", "unit",
                          "variant", "cached", "fallback_reason"):
                if field in payload:
                    row[field] = payload[field]
            row["sources"] = json.dumps(payload.get("sources", []), ensure_ascii=False)
    except requests.exceptions.RequestException as exc:
        row["transport_error"] = type(exc).__name__
    row["latency_seconds"] = round(time.perf_counter() - started, 3)
    return row, payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=["all", "local", "web", "general", "invalid"], default="local")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--run", action="store_true", help="Without this flag, only list cases; no API calls.")
    args = parser.parse_args()
    cases = [case for case in CASES if args.group == "all" or case[1] == args.group]
    if not args.run:
        for case in cases:
            print(case[0], case[1], repr(case[2]), "—", case[3])
        print("Chưa gọi API. Thêm --run để chạy nhóm này.")
        return

    stamp = datetime.now(timezone(timedelta(hours=7))).strftime("%Y%m%d_%H%M%S_%f")
    output = Path(__file__).resolve().parent / "evaluation_price" / stamp
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in cases:
        print("ĐANG TEST:", case[0], repr(case[2]), flush=True)
        row, payload = collect(case, args.base_url)
        rows.append(row)
        (output / f"{case[0]}.json").write_text(
            json.dumps({"request": {"product_name": case[2]}, "evaluation": row,
                        "response": payload}, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        print("HTTP:", row["http_status"], "Nguồn:", row["price_source"],
              "Thời gian:", row["latency_seconds"], flush=True)
        if row["fallback_reason"] == "gemini_http_429":
            print("Dừng nhóm vì quota Gemini; không tự retry.")
            break
        if row["transport_error"]:
            print("Dừng nhóm vì lỗi kết nối hoặc phản hồi; kiểm tra server trước.")
            break

    with (output / "review.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # API success only measures availability; it does not establish correct prices.
    summary = {"planned_cases": len(cases), "executed_cases": len(rows),
               "http_200": sum(row["http_status"] == 200 for row in rows),
               "api_success": sum(row["success"] is True for row in rows),
               "manual_quality_review": "Chưa chấm; HTTP 200 không phải độ chính xác."}
    for cached in (False, True):
        times = [row["latency_seconds"] for row in rows
                 if row["cached"] is cached and row["http_status"] == 200]
        if times:
            summary["cached" if cached else "not_cached"] = {
                "count": len(times), "median_seconds": statistics.median(times),
                "max_seconds": max(times),
            }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Kết quả:", output)
    print("Chấm review.csv bằng: đạt / không đạt / chưa xác minh / không áp dụng.")


if __name__ == "__main__":
    main()
