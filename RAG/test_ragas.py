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
    BASE_DIR
    / "RAG"
    / "evaluation_runs"
    / "20261010_222153_1284c7"
)
DATA_FILE = RUN_DIR / "ragas_dataset.json"

JUDGE_MODEL = "qwen2.5:7b"
OLLAMA_URL = "http://127.0.0.1:11434/v1"


async def main():
    samples = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    sample = samples[0]

    print("CÂU HỎI:", sample["user_input"])
    print("CÂU TRẢ LỜI:", sample["response"])
    print("SỐ CONTEXT:", len(sample["retrieved_contexts"]))
    print("MÔ HÌNH CHẤM:", JUDGE_MODEL)
    print("ĐANG CHẤM FAITHFULNESS…", flush=True)

    started = time.perf_counter()
    score = None
    error = None

    try:
        async with AsyncOpenAI(
            base_url=OLLAMA_URL,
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

            result = await asyncio.wait_for(
                metric.ascore(
                    user_input=sample["user_input"],
                    response=sample["response"],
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
        print("LỖI CHẤM:", error)

    report = {
        "sample_index": 0,
        "user_input": sample["user_input"],
        "metric": "faithfulness",
        "score": score,
        "error": error,
        "judge_model": JUDGE_MODEL,
        "ragas_version": version("ragas"),
        "langchain_community_version": version("langchain-community"),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "dataset_sha256": hashlib.sha256(
            DATA_FILE.read_bytes()
        ).hexdigest(),
    }

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = RUN_DIR / f"ragas_pilot_{stamp}.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nKẾT QUẢ:")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("ĐÃ LƯU:", output)


if __name__ == "__main__":
    asyncio.run(main())