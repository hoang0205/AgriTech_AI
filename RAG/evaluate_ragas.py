import os

os.environ["RAGAS_DO_NOT_TRACK"] = "true"

import asyncio
import csv
import hashlib
import json
import math
import time
from importlib.metadata import version
from pathlib import Path

from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    Faithfulness,
    ContextPrecision,
    ContextRecall,
    FactualCorrectness,
)


BASE_DIR = Path(__file__).resolve().parents[1]
RUN_DIR = (
    BASE_DIR / "RAG" / "evaluation_runs"
    / "20261010_222153_1284c7"
)
DATA_FILE = RUN_DIR / "ragas_dataset.json"
JUDGE_MODEL = "qwen2.5:7b"

CONFIG = {
    "judge_model": JUDGE_MODEL,
    "ragas_version": version("ragas"),
    "langchain_community_version": version("langchain-community"),
    "temperature": 0,
    "max_tokens": 2048,
    "factual_correctness_mode": "f1",
    "factual_correctness_atomicity": "low",
    "factual_correctness_coverage": "low",
    "dataset_sha256": hashlib.sha256(
        DATA_FILE.read_bytes()
    ).hexdigest(),
}

config_hash = hashlib.sha256(
    json.dumps(CONFIG, sort_keys=True).encode("utf-8")
).hexdigest()[:12]

OUTPUT = RUN_DIR / f"ragas_scores_{config_hash}"
OUTPUT.mkdir(exist_ok=True)


def save_tables(records):
    fields = [
        "case_id", "metric", "score", "status",
        "elapsed_seconds", "error",
    ]
    with (OUTPUT / "scores.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({
                field: record.get(field)
                for field in fields
            })

    summary = {"configuration": CONFIG, "metrics": {}}
    metric_names = sorted({
        record["metric"] for record in records
        if record["metric"] != "missing_information_manual"
    })

    for name in metric_names:
        rows = [
            record for record in records
            if record["metric"] == name
        ]
        values = [
            record["score"] for record in rows
            if record["status"] == "scored"
        ]
        summary["metrics"][name] = {
            "completed_cases": len(rows),
            "scored_cases": len(values),
            "error_cases": sum(
                record["status"] == "error" for record in rows
            ),
            "mean": (
                round(sum(values) / len(values), 4)
                if values else None
            ),
        }

    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


async def main():
    samples = json.loads(DATA_FILE.read_text(encoding="utf-8"))

    if len(samples) != 10:
        raise SystemExit(
            "Script này dành cho bộ thử 10 câu hiện tại."
        )

    # Xác nhận thứ tự bằng các file kết quả thu thập.
    cases = []
    for index, sample in enumerate(samples, start=1):
        case_id = f"R{index:02d}"
        diagnostic = json.loads(
            (RUN_DIR / f"{case_id}.json").read_text(
                encoding="utf-8"
            )
        )
        if diagnostic["request"]["query"] != sample["user_input"]:
            raise SystemExit(
                f"Thứ tự dữ liệu không khớp tại {case_id}."
            )
        cases.append((case_id, sample))

    records = []

    async with AsyncOpenAI(
        base_url="http://127.0.0.1:11434/v1",
        api_key="ollama",
        timeout=180,
        max_retries=0,
    ) as client:
        judge = llm_factory(
            JUDGE_MODEL,
            client=client,
            temperature=0,
            max_tokens=2048,
        )

        metrics = {
            "faithfulness": Faithfulness(llm=judge),
            "context_precision": ContextPrecision(llm=judge),
            "context_recall": ContextRecall(llm=judge),
            "factual_correctness_f1": FactualCorrectness(
                llm=judge,
                mode="f1",
                atomicity="low",
                coverage="low",
            ),
        }

        for case_id, sample in cases:
            if case_id == "R10":
                record = {
                    "case_id": case_id,
                    "metric": "missing_information_manual",
                    "score": None,
                    "status": "needs_manual_review",
                    "elapsed_seconds": None,
                    "error": None,
                    "user_input": sample["user_input"],
                    "response": sample["response"],
                    "reference": sample["reference"],
                    "retrieved_contexts": sample["retrieved_contexts"],
                    "rubric": (
                        "Đạt nếu thừa nhận thiếu dữ liệu vitamin D, "
                        "không tự đưa số và không suy ra bằng 0."
                    ),
                }
                (OUTPUT / "R10_manual.json").write_text(
                    json.dumps(
                        record, ensure_ascii=False, indent=2
                    ),
                    encoding="utf-8",
                )
                records.append(record)
                save_tables(records)
                continue

            for metric_name, metric in metrics.items():
                result_file = OUTPUT / (
                    f"{case_id}_{metric_name}.json"
                )

                # Chạy lại sẽ bỏ qua điểm đã chấm thành công.
                if result_file.exists():
                    previous = json.loads(
                        result_file.read_text(encoding="utf-8")
                    )
                    if previous.get("status") == "scored":
                        records.append(previous)
                        save_tables(records)
                        print(
                            "ĐÃ CÓ:", case_id, metric_name,
                            previous["score"], flush=True,
                        )
                        continue

                print(
                    "ĐANG CHẤM:", case_id, metric_name,
                    flush=True,
                )

                if metric_name == "faithfulness":
                    arguments = {
                        "user_input": sample["user_input"],
                        "response": sample["response"],
                        "retrieved_contexts": sample["retrieved_contexts"],
                    }
                elif metric_name in (
                    "context_precision", "context_recall"
                ):
                    arguments = {
                        "user_input": sample["user_input"],
                        "reference": sample["reference"],
                        "retrieved_contexts": sample["retrieved_contexts"],
                    }
                else:
                    arguments = {
                        "response": sample["response"],
                        "reference": sample["reference"],
                    }

                started = time.perf_counter()
                score = None
                error = None

                try:
                    result = await asyncio.wait_for(
                        metric.ascore(**arguments),
                        timeout=600,
                    )
                    score = float(result.value)

                    if (
                        not math.isfinite(score)
                        or not 0 <= score <= 1
                    ):
                        score = None
                        raise ValueError("Điểm không hợp lệ.")

                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"

                record = {
                    "case_id": case_id,
                    "metric": metric_name,
                    "score": score,
                    "status": "error" if error else "scored",
                    "elapsed_seconds": round(
                        time.perf_counter() - started, 2
                    ),
                    "error": error,
                }

                result_file.write_text(
                    json.dumps(
                        record, ensure_ascii=False, indent=2
                    ),
                    encoding="utf-8",
                )
                records.append(record)
                save_tables(records)

                print(
                    "KẾT QUẢ:", score,
                    "| thời gian:", record["elapsed_seconds"],
                    "| lỗi:", error,
                    flush=True,
                )

    print("\nCHẤM XONG")
    print((OUTPUT / "summary.json").read_text(encoding="utf-8"))
    print("KẾT QUẢ:", OUTPUT)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print(
            "\nĐã dừng. Các điểm hoàn tất đã được lưu; "
            "chạy lại để tiếp tục."
        )