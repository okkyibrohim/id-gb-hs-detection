import argparse
import os
import re

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--input-dir", default="example_data/output")
parser.add_argument("--output-dir", default="dataset")
args = parser.parse_args()


def anonymize(text):
    text = re.sub(r"https?://\S+", "URL", text)
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "EMAIL", text)
    text = re.sub(r"@(?!USER\b)\w+", "@USER", text)
    text = re.sub(r"\b(?:\+62|62|0)8\d{8,11}\b", "PHONE", text)
    return text


os.makedirs(args.output_dir, exist_ok=True)
for name in ["train", "validation", "test"]:
    df = pd.read_csv(os.path.join(args.input_dir, f"{name}.csv"))
    out = df[["id", "text", "final_label"]].copy()
    out["text"] = out["text"].apply(anonymize)
    out.to_csv(os.path.join(args.output_dir, f"{name}.csv"), index=False)
    print(f"{name}: {len(out)} baris, {(out['text'] != df['text']).sum()} teks diubah")
