"""Fleiss' kappa per project untuk tiga anotator, lalu dirata-rata.

Input : CSV dengan kolom project, ann_1, ann_2, ann_3.
Output: CSV berisi project, n, kappa, dengan baris MEAN (rata-rata kappa antar project) di akhir.
"""
import argparse
import os

import pandas as pd
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa

ANNOTATORS = ["ann_1", "ann_2", "ann_3"]

parser = argparse.ArgumentParser()
parser.add_argument("--input", default="example_data/annotations_dummy.csv")
parser.add_argument("--output", default="example_data/output/fleiss_kappa.csv")
args = parser.parse_args()

df = pd.read_csv(args.input)

rows = []
# sort=False supaya urutan project sama dengan di berkas
for project, group in df.groupby("project", sort=False):
    # tabel item x kategori berisi jumlah anotator yang memilih tiap kategori
    table, _ = aggregate_raters(group[ANNOTATORS].to_numpy())
    kappa = fleiss_kappa(table, method="fleiss")
    rows.append({"project": project, "n": len(group), "kappa": round(kappa, 4)})

result = pd.DataFrame(rows)
mean_row = {"project": "MEAN", "n": result["n"].sum(), "kappa": round(result["kappa"].mean(), 4)}
result = pd.concat([result, pd.DataFrame([mean_row])], ignore_index=True)

os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
result.to_csv(args.output, index=False)
print(result.to_string(index=False))

lowest = result[result["project"] != "MEAN"].nsmallest(1, "kappa").iloc[0]
print(f"\nKappa terendah: {lowest['project']} ({lowest['kappa']})")
