
import os
import pandas as pd

BASE_DIR = "data/hindi_source"

# Inspect README
readme_path = os.path.join(BASE_DIR, "README.md")

print("\n========== README ==========")

with open(readme_path, "r", encoding="utf-8") as file:
    print(file.read())

# Inspect Excel datasets
for filename in ["train.xlsx", "test.xlsx"]:

    path = os.path.join(BASE_DIR, "data", filename)

    print("\n" + "=" * 60)
    print("FILE:", filename)
    print("=" * 60)

    excel = pd.ExcelFile(path)

    print("\nSheets:", excel.sheet_names)

    for sheet in excel.sheet_names:

        df = pd.read_excel(path, sheet_name=sheet)

        print("\nSheet:", sheet)
        print("Shape:", df.shape)

        print("\nColumns:")
        print(df.columns.tolist())

        print("\nFirst 5 rows:")
        print(df.head().to_string())

        print("\nMissing values:")
        print(df.isnull().sum().to_string())

        print("\nUnique values per column:")
        for column in df.columns:
            print(
                column,
                "->",
                df[column].nunique()
            )

        print("\nPossible sentiment distributions:")
        for column in df.columns:
            if df[column].nunique() <= 10:
                print("\n", column)
                print(df[column].value_counts(dropna=False))

# Check for license files
print("\n========== LICENSE FILES ==========")

for root, dirs, files in os.walk(BASE_DIR):
    dirs[:] = [
        d for d in dirs
        if d != ".git"
    ]

    for filename in files:
        if "license" in filename.lower():
            print(os.path.join(root, filename))
