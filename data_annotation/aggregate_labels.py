"""Menentukan label final dari label tiga anotator dengan majority vote.

Input : CSV dengan kolom id, project, text, ann_1, ann_2, ann_3.
Output: CSV yang sama ditambah kolom ann_4, final_label, dan status.

Status:
  unanimous    : ketiga anotator sama
  majority     : dua dari tiga sama
  ann_4        : ketiganya beda (disagreement), label final dari anotator keempat
  disagreement : ketiganya beda dan ann_4 belum diisi, final_label kosong

Item disagreement ditulis ke satu CSV per project (hanya project yang punya disagreement) di folder
--disagreement-dir. Anotator keempat mengisi kolom ann_4 langsung di berkas itu, lalu skrip ini dijalankan
lagi dengan perintah yang sama. Isian ann_4 yang sudah ada dibaca dulu dan dipertahankan.
"""
import argparse
import glob
import os

import pandas as pd

ANNOTATORS = ["ann_1", "ann_2", "ann_3"]

parser = argparse.ArgumentParser()
parser.add_argument("--input", default="example_data/annotations_dummy.csv")
parser.add_argument("--output", default="example_data/output/final_labels.csv")
parser.add_argument("--disagreement-dir", default="example_data/output/disagreement")
args = parser.parse_args()

df = pd.read_csv(args.input)

if df[ANNOTATORS].isna().any().any():
    raise SystemExit("Ada label ann_1 sampai ann_3 yang kosong. Lengkapi dulu sebelum agregasi.")

# ann_4 yang sudah diisi di berkas disagreement dari jalan sebelumnya
files = glob.glob(os.path.join(args.disagreement_dir, "*.csv"))
# sep=None mendeteksi pemisah otomatis (Excel berbahasa Indonesia menyimpan CSV dengan titik koma)
ann4 = pd.concat([pd.read_csv(f, usecols=["id", "ann_4"], sep=None, engine="python", encoding="utf-8-sig") for f in files]) if files else pd.DataFrame(columns=["id", "ann_4"])
ann4 = ann4.dropna(subset=["ann_4"])

unknown = set(ann4["ann_4"]) - set(df[ANNOTATORS].stack())
if unknown:
    raise SystemExit(f"Label ann_4 tidak dikenal: {unknown}")

df = df.merge(ann4, on="id", how="left", validate="one_to_one")

final_labels = []
statuses = []
for _, row in df.iterrows():
    counts = row[ANNOTATORS].value_counts()
    if counts.iloc[0] == 3:
        final_labels.append(counts.index[0])
        statuses.append("unanimous")
    elif counts.iloc[0] == 2:
        final_labels.append(counts.index[0])
        statuses.append("majority")
    elif pd.notna(row["ann_4"]):
        final_labels.append(row["ann_4"])
        statuses.append("ann_4")
    else:
        final_labels.append(None)
        statuses.append("disagreement")

df["final_label"] = final_labels
df["status"] = statuses

os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
df.to_csv(args.output, index=False)
print(df["status"].value_counts().to_string())

# satu CSV per project untuk semua item yang ketiga anotatornya beda, ann_4 yang sudah terisi ikut ditulis
three_way = df[df["status"].isin(["ann_4", "disagreement"])]
os.makedirs(args.disagreement_dir, exist_ok=True)
print()
for project in df["project"].unique():
    group = three_way[three_way["project"] == project]
    if group.empty:
        continue
    path = os.path.join(args.disagreement_dir, f"disagreement_{project}.csv")
    group[["id", "project", "text"] + ANNOTATORS + ["ann_4"]].to_csv(path, index=False, encoding="utf-8-sig")
    pending = (group["status"] == "disagreement").sum()
    print(f"{project}: {len(group)} item disagreement, {pending} belum diisi ann_4 -> {path}")
