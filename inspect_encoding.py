
import pandas as pd
import ftfy

BASE = "data/hindi_source/data"

for filename in ["train.xlsx", "test.xlsx"]:
    df = pd.read_excel(f"{BASE}/{filename}")

    print("\n==========", filename, "==========")

    changed = 0

    for _, row in df.iterrows():
        original = str(row["content_hindi"])
        fixed = ftfy.fix_text(original)

        if original != fixed:
            changed += 1

            if changed <= 8:
                print("\nORIGINAL:")
                print(original[:300])

                print("\nREPAIRED:")
                print(fixed[:300])
                print("-" * 60)

    print("\nTotal reviews changed:", changed)
    print("Total reviews:", len(df))
