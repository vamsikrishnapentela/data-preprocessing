"""Clean fictional expense data and create category-wise analysis."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

REQUIRED_COLUMNS = ["Date", "Category", "Description", "Amount", "Payment_Method"]

def clean_expenses(data: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy; invalid dates and negative/non-numeric amounts are removed."""
    missing_columns = set(REQUIRED_COLUMNS) - set(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    df = data[REQUIRED_COLUMNS].copy()
    df = df.drop_duplicates()

    # Normalize text and category labels.
    for col in ["Category", "Description", "Payment_Method"]:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace("", pd.NA)

    df["Category"] = df["Category"].str.title().fillna("Uncategorized")
    df["Description"] = df["Description"].fillna("No description")
    df["Payment_Method"] = df["Payment_Method"].str.upper().fillna("UNKNOWN")

    # Parse dates and amounts; discard records that cannot be interpreted safely.
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df = df[df["Amount"].isna() | (df["Amount"] >= 0)]

    # Impute missing amounts with the median of valid non-negative amounts.
    valid_amounts = df["Amount"].dropna()
    if not valid_amounts.empty:
        median_amount = float(np.median(valid_amounts.to_numpy()))
        df["Amount"] = df["Amount"].fillna(median_amount)
    else:
        # No usable amount exists: keep rows but mark amount as zero for safe aggregation.
        df["Amount"] = df["Amount"].fillna(0.0)

    df["Amount"] = df["Amount"].astype(float).round(2)
    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
    return df.reset_index(drop=True)

def analyze_expenses(cleaned: pd.DataFrame):
    totals = (cleaned.groupby("Category", dropna=False)["Amount"]
              .sum().sort_values(ascending=False).rename("Total_Expense")
              .reset_index())
    stats = {
        "records": int(len(cleaned)),
        "total_expense": float(np.sum(cleaned["Amount"].to_numpy())),
        "average_expense": float(np.mean(cleaned["Amount"].to_numpy())) if len(cleaned) else 0.0,
        "median_expense": float(np.median(cleaned["Amount"].to_numpy())) if len(cleaned) else 0.0,
    }
    return totals, stats

def save_chart(totals: pd.DataFrame, output_path: Path):
    plt.figure(figsize=(9, 5))
    plt.bar(totals["Category"], totals["Total_Expense"])
    plt.title("Category-wise Expense Totals")
    plt.xlabel("Expense Category")
    plt.ylabel("Total Expense (₹)")
    plt.xticks(rotation=25, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Clean and analyze expense data.")
    parser.add_argument("--input", default="expenses.csv", help="Input CSV path")
    parser.add_argument("--output-dir", default=".", help="Folder for generated outputs")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(args.input)
    cleaned = clean_expenses(source)
    totals, stats = analyze_expenses(cleaned)

    cleaned.to_csv(output_dir / "clean.csv", index=False)
    totals.to_csv(output_dir / "category_totals.csv", index=False)
    save_chart(totals, output_dir / "category_expenses.png")

    print("CLEANING AND ANALYSIS COMPLETE")
    print(f"Input rows: {len(source)}")
    print(f"Cleaned rows: {len(cleaned)}")
    print(f"Rows removed: {len(source) - len(cleaned)}")
    print(f"Total expense: ₹{stats['total_expense']:.2f}")
    print(f"Average expense: ₹{stats['average_expense']:.2f}")
    print("\nCategory totals:")
    print(totals.to_string(index=False))

if __name__ == "__main__":
    main()
