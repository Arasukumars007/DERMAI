import argparse
from pathlib import Path
import pandas as pd

def main():
    parser = argparse.ArgumentParser(description="Explore DermAI metadata CSV")
    parser.add_argument("--csv", required=True, help="Path to metadata.csv")
    parser.add_argument("--out", default="analysis/output", help="Output directory")
    args = parser.parse_args()
    df = pd.read_csv(args.csv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lines = [
        "DERMAI METADATA EDA",
        "=" * 40,
        f"Rows: {len(df)}",
        f"Columns: {len(df.columns)}",
        f"Unique image IDs: {df['img_id'].nunique() if 'img_id' in df else 'N/A'}",
        f"Unique patient IDs: {df['patient_id'].nunique() if 'patient_id' in df else 'N/A'}",
        "",
        "COLUMN TYPES",
        df.dtypes.astype(str).to_string(),
        "",
        "MISSING VALUES",
        df.isna().sum().sort_values(ascending=False).to_string(),
    ]
    if "diagnostic" in df.columns:
        counts = df["diagnostic"].value_counts(dropna=False).rename_axis("diagnostic").reset_index(name="records")
        counts["percentage"] = (counts["records"] / len(df) * 100).round(2)
        counts.to_csv(out / "class_distribution.csv", index=False)
        lines += ["", "DIAGNOSTIC CLASS DISTRIBUTION", counts.to_string(index=False)]
    if "age" in df.columns:
        lines += ["", "AGE SUMMARY", df["age"].describe().to_string()]
    (out / "eda_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved outputs to: {out.resolve()}")

if __name__ == "__main__":
    main()
