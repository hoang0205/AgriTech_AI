import os

os.environ["RAGAS_DO_NOT_TRACK"] = "true"

import asyncio
import hashlib
import json
import math
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness


BASE_DIR = Path(__file__).resolve().parents[1]
RUN_DIR = (
    BASE_DIR / "RAG" / "evaluation_runs"
    / "20261010_222153_1284c7"
)
DATA_FILE = RUN_DIR / "ragas_dataset.json"
JUDGE_MODEL = "qwen2.5:7b"


async def main():
    samples = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    sample = samples[0]
    original = sample["response"]

    if original.count("120 kcal") != 1:
        raise SystemExit(
            "Không tìm thấy đúng một cụm '120 kcal'. "
            "Cần kiểm tra câu trả lời trước khi tạo bản sai."
        )

    incorrect = original.replace("120 kcal", "22,5 kcal", 1)

    print("CÂU HỎI:", sample["user_input"])
    print("THAY ĐỔI CÓ CHỦ ĐÍCH: 120 kcal → 22,5 kcal")
    print("Giữ nguyên protein và context.\n")

    results = []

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
        metric = Faithfulness(llm=judge)

        for label, answer in [
            ("original", original),
            ("incorrect_energy", incorrect),
        ]:
            print("ĐANG CHẤM:", label, flush=True)
            started = time.perf_counter()
            score = None
            error = None

            try:
                result = await asyncio.wait_for(
                    metric.ascore(
                        user_input=sample["user_input"],
                        response=answer,
                        retrieved_contexts=sample["retrieved_contexts"],
                    ),
                    timeout=600,
                )
                score = float(result.value)

                if not math.isfinite(score) or not 0 <= score <= 1:
                    score = None
                    raise ValueError("Điểm chấm không hợp lệ.")

            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"

            row = {
                "label": label,
                "response": answer,
                "score": score,
                "error": error,
                "elapsed_seconds": round(
                    time.perf_counter() - started, 2
                ),
            }
            results.append(row)
            print(json.dumps(row, ensure_ascii=False, indent=2))

    original_score = results[0]["score"]
    incorrect_score = results[1]["score"]

    if original_score is None or incorrect_score is None:
        conclusion = "Chưa kết luận được vì có lỗi chấm."
        detected = None
    else:
        detected = incorrect_score < original_score
        conclusion = (
            "Mô hình chấm cho câu sai điểm thấp hơn câu gốc."
            if detected else
            "Mô hình chấm chưa phân biệt được lỗi năng lượng này."
        )

    report = {
        "metric": "faithfulness",
        "judge_model": JUDGE_MODEL,
        "ragas_version": version("ragas"),
        "langchain_community_version": version("langchain-community"),
        "dataset_sha256": hashlib.sha256(
            DATA_FILE.read_bytes()
        ).hexdigest(),
        "results": results,
        "detected_injected_error": detected,
        "conclusion": conclusion,
    }

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = RUN_DIR / f"judge_check_{stamp}.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nKẾT LUẬN:", conclusion)
    print("ĐIỂM CÂU GỐC:", original_score)
    print("ĐIỂM CÂU SAI:", incorrect_score)
    print("ĐÃ LƯU:", output)


if __name__ == "__main__":
    asyncio.run(main())