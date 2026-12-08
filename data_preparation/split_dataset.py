import argparse
import os

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42

parser = argparse.ArgumentParser()
parser.add_argument("--input", default="example_data/output/final_labels.csv")
parser.add_argument("--output-dir", default="example_data/output")
args = parser.parse_args()

df = pd.read_csv(args.input)

n_before = len(df)
df = df.dropna(subset=["final_label"])
print(f"Data berlabel final: {len(df)} dari {n_before}")

# train_test_split mengacak data sebelum membagi
train_val, test = train_test_split(
    df, test_size=0.2, stratify=df["final_label"], random_state=SEED
)
train, validation = train_test_split(
    train_val, test_size=0.2, stratify=train_val["final_label"], random_state=SEED
)

os.makedirs(args.output_dir, exist_ok=True)
train.to_csv(os.path.join(args.output_dir, "train.csv"), index=False)
validation.to_csv(os.path.join(args.output_dir, "validation.csv"), index=False)
test.to_csv(os.path.join(args.output_dir, "test.csv"), index=False)

distribution = pd.DataFrame({
    "train": train["final_label"].value_counts(),
    "validation": validation["final_label"].value_counts(),
    "test": test["final_label"].value_counts(),
}).fillna(0).astype(int)
distribution.loc["TOTAL"] = distribution.sum()
distribution.to_csv(os.path.join(args.output_dir, "label_distribution.csv"))
print(distribution.to_string())
