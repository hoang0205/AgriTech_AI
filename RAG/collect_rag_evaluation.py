import hashlib
import json
import re
import time
import uuid
from datetime import datetime
from pathlib import Path

import requests


BASE_DIR = Path(__file__).resolve().parents[1]
CASE_FILE = BASE_DIR / "RAG" / "rag_eval_cases.json"
API_URL = "http://127.0.0.1:8000/api/chat"

if not CASE_FILE.exists():
    raise SystemExit(
        "Chưa có RAG/rag_eval_cases.json. "
        "Tạo file chứa bộ câu hỏi và đáp án chuẩn trước."
    )

cases = json.loads(CASE_FILE.read_text(encoding="utf-8-sig"))
if not isinstance(cases, list) or not cases:
    raise SystemExit("Bộ câu hỏi phải là một danh sách không rỗng.")

required = {"id", "product_name", "user_input", "reference"}
seen_ids = set()

for case in cases:
    if not isinstance(case, dict) or not required.issubset(case):
        raise SystemExit("Có ca thiếu trường bắt buộc.")
    if case["id"] in seen_ids:
        raise SystemExit(f"Trùng ID: {case['id']}")
    seen_ids.add(case["id"])

run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
output = BASE_DIR / "RAG" / "evaluation_runs" / run_id
output.mkdir(parents=True, exist_ok=False)

samples = []
diagnostics = []

for case in cases:
    print("\n" + "=" * 60)
    print("TEST:", case["id"])
    print("CÂU HỎI:", case["user_input"], flush=True)

    # Mỗi câu dùng phiên riêng để tránh lịch sử câu trước ảnh hưởng.
    payload = {
        "query": case["user_input"],
        "product_name": case["product_name"],
        "user_id": "rag_evaluation",
        "session_id": f"rag_eval_{run_id}_{case['id']}",
    }

    started = time.perf_counter()
    response_data = None
    error = ""
    http_status = None
    chunks = []

    try:
        response = requests.post(
            API_URL,
            json=payload,
            timeout=(5, 180),
        )
        http_status = response.status_code
        response.raise_for_status()
        response_data = response.json()

        if response_data.get("status") != "success":
            raise ValueError("API không trả status=success.")

        answer = response_data.get("answer")
        context = response_data.get("context_used")

        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Câu trả lời trống hoặc sai định dạng.")
        if not isinstance(context, str):
            raise ValueError("Thiếu context_used dạng chuỗi.")

        if context.strip():
            # Chunk Markdown hiện tại có dạng:
            # # Tên sản phẩm
            # ## Tên mục
            # Nội dung
            # Tách theo ranh giới này, không tách từng đoạn văn.
            chunks = [
                chunk.strip()
                for chunk in re.split(
                    r"(?m)(?=^# [^\n]+\n## )", context
                )
                if chunk.strip()
            ]

            if any(
                not re.match(r"^# [^\n]+\n## ", chunk)
                for chunk in chunks
            ):
                raise ValueError(
                    "Context không theo định dạng chunk đã kiểm tra. "
                    "Cần kiểm tra lại trước khi chấm retrieval."
                )

        samples.append({
            "user_input": case["user_input"],
            "retrieved_contexts": chunks,
            "response": answer,
            "reference": case["reference"],
        })

        print("TRẢ LỜI:")
        print(answer)
        print("SỐ CHUNK:", len(chunks))

    except (requests.exceptions.RequestException, ValueError, AttributeError) as exc:
        error = str(exc)
        print("LỖI:", error)

    elapsed = round(time.perf_counter() - started, 3)
    print("THỜI GIAN:", elapsed, "giây")

    diagnostic = {
        "case_id": case["id"],
        "group": case.get("group", ""),
        "http_status": http_status,
        "latency_seconds": elapsed,
        "error": error,
        "included_in_ragas_dataset": not bool(error),
        "request": payload,
        "api_response": response_data,
    }
    diagnostics.append(diagnostic)

    (output / f"{case['id']}.json").write_text(
        json.dumps(diagnostic, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

(output / "ragas_dataset.json").write_text(
    json.dumps(samples, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

summary = {
    "run_id": run_id,
    "planned_cases": len(cases),
    "collected_cases": len(samples),
    "failed_cases": len(cases) - len(samples),
    "reference_file_sha256": hashlib.sha256(
        CASE_FILE.read_bytes()
    ).hexdigest(),
    "evaluation_scope": "Toàn bộ luồng RAG, gồm nhánh trả lời trực tiếp.",
    "quality_scores": "Chưa chấm Ragas.",
}

(output / "summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("\nTHU THẬP XONG:")
print(json.dumps(summary, ensure_ascii=False, indent=2))
print("KẾT QUẢ:", output)