"""Menggabungkan ekspor Doccano semua project jadi satu CSV untuk skrip agregasi dan kappa.

Struktur input: satu folder per project, nama project ada dalam kurung pada nama folder, berisi
gbhs_1.csv, gbhs_2.csv, gbhs_3.csv (ekspor Doccano per anotator). Contoh:
  Hasil Anotasi/Gender-Based Hate Speech Detection 4 (Dataset_X_V1)/gbhs_1.csv

Setiap CSV punya kolom id, text, label. Ketiga anotator harus melabeli item yang sama (id dan teks sama).
Output: CSV dengan kolom id, project, text, ann_1, ann_2, ann_3 (ann_1 = gbhs_1, dan seterusnya).
"""
import argparse
import os
import re

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--input-dir", default="data_private/Hasil Anotasi")
parser.add_argument("--output", default="data_private/annotations.csv")
args = parser.parse_args()

# urutkan folder menurut angka pertama pada namanya (project 2 sebelum project 10)
folders = sorted(os.listdir(args.input_dir), key=lambda name: int(re.search(r"\d+", name).group()))

parts = []
for folder in folders:
    project = re.search(r"\((.+)\)", folder).group(1)

    merged = None
    for i in [1, 2, 3]:
        path = os.path.join(args.input_dir, folder, f"gbhs_{i}.csv")
        df = pd.read_csv(path, usecols=["id", "text", "label"], dtype=str)
        if merged is None:
            merged = df.rename(columns={"label": "ann_1"})
            continue
        df = df.rename(columns={"text": f"text_{i}", "label": f"ann_{i}"})
        merged = merged.merge(df, on="id", validate="one_to_one")
        if len(merged) != len(df) or not (merged["text"] == merged[f"text_{i}"]).all():
            raise SystemExit(f"{project}: id atau teks gbhs_1 dan gbhs_{i} tidak sama")
        merged = merged.drop(columns=f"text_{i}")

    merged.insert(1, "project", project)
    parts.append(merged)
    print(f"{project}: {len(merged)} item")

result = pd.concat(parts, ignore_index=True)
os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
result.to_csv(args.output, index=False)
print(f"\nTotal {len(result)} item dari {len(parts)} project, ditulis ke {args.output}")
