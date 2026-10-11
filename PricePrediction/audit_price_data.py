import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "market_prices.csv"
OUTPUT_DIR = BASE_DIR / "evaluation_price_audit"


def main():
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")

    required = [
        "date", "category", "product_name",
        "price_hcm", "price_hn", "market_price",
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột: {missing}")

    df["date"] = pd.to_datetime(df["date"], errors="raise")
    price_columns = ["price_hcm", "price_hn", "market_price"]
    for column in price_columns:
        df[column] = pd.to_numeric(df[column], errors="raise")

    # Kiểm tra dữ liệu gốc trước khi loại dòng trùng.
    summary = {
        "rows": int(len(df)),
        "unique_dates": int(df["date"].nunique()),
        "products": int(df["product_name"].nunique()),
        "date_start": str(df["date"].min().date()),
        "date_end": str(df["date"].max().date()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "duplicate_date_product_rows": int(
            df.duplicated(["date", "product_name"]).sum()
        ),
        "missing_values": {
            column: int(df[column].isna().sum())
            for column in required
        },
        "nonpositive_prices": {
            column: int((df[column] <= 0).sum())
            for column in price_columns
        },
    }

    variation = (
        df.groupby("product_name")[price_columns]
        .nunique()
        .rename(columns={
            column: f"{column}_unique_values"
            for column in price_columns
        })
    )
    summary["products_with_market_price_changes"] = int(
        (variation["market_price_unique_values"] > 1).sum()
    )
    summary["products_with_any_price_changes"] = int(
        (variation > 1).any(axis=1).sum()
    )

    # Chỉ bỏ bản sao hoàn toàn. Không tự chọn giữa các giá mâu thuẫn.
    clean = df.drop_duplicates().copy()
    if clean.duplicated(["date", "product_name"]).any():
        summary["baseline_status"] = (
            "Không tính: có nhiều bản ghi khác nhau cùng ngày/sản phẩm."
        )
        baseline_rows = pd.DataFrame()
    else:
        clean = clean.sort_values(["product_name", "date"])
        grouped = clean.groupby("product_name")
        clean["previous_market_price"] = grouped["market_price"].shift(1)
        clean["previous_date"] = grouped["date"].shift(1)

        dates = sorted(clean["date"].unique())
        if len(dates) < 5:
            raise ValueError("Cần ít nhất 5 ngày để kiểm tra theo thời gian.")

        # Dành khoảng 20% ngày cuối để kiểm tra.
        cutoff = pd.Timestamp(dates[int(len(dates) * 0.8)])

        # Chỉ đo dự đoán một ngày sau, với giá hôm trước đã có sẵn.
        one_day_gap = (
            clean["date"] - clean["previous_date"]
        ).dt.days.eq(1)

        baseline_rows = clean[
            (clean["date"] >= cutoff)
            & one_day_gap
            & (clean["market_price"] > 0)
            & (clean["previous_market_price"] > 0)
        ].copy()

        summary["test_start"] = str(cutoff.date())
        summary["baseline_test_rows"] = int(len(baseline_rows))

        if baseline_rows.empty:
            summary["baseline_status"] = "Không đủ cặp ngày liên tiếp hợp lệ."
        else:
            actual = baseline_rows["market_price"]
            predicted = baseline_rows["previous_market_price"]

            summary["baseline_status"] = "Đã tính"
            summary["baseline"] = {
                "method": "Dự đoán giá ngày t bằng giá thực tế ngày t-1",
                "MAE": float(mean_absolute_error(actual, predicted)),
                "RMSE": float(mean_squared_error(actual, predicted) ** 0.5),
                "R2": (
                    float(r2_score(actual, predicted))
                    if actual.nunique() > 1 else None
                ),
            }
            baseline_rows["absolute_error"] = (
                actual - predicted
            ).abs()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    variation.to_csv(
        OUTPUT_DIR / "variation_by_product.csv",
        encoding="utf-8-sig",
    )
    if not baseline_rows.empty:
        baseline_rows.to_csv(
            OUTPUT_DIR / "baseline_predictions.csv",
            index=False,
            encoding="utf-8-sig",
        )

    with (OUTPUT_DIR / "data_audit.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, ensure_ascii=False, indent=2, allow_nan=False)

    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    print(f"\nKết quả lưu tại: {OUTPUT_DIR}")

    if summary["products_with_any_price_changes"] == 0:
        print(
            "\nNHẬN XÉT: Giá từng sản phẩm không thay đổi theo thời gian. "
            "Bộ dữ liệu chưa kiểm chứng được khả năng dự đoán biến động giá."
        )


if __name__ == "__main__":
    main()