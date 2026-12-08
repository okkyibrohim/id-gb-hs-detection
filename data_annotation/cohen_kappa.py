"""Cohen's kappa antar dua anotator, dipakai untuk test set.

Input : CSV dengan kolom label tiap anotator. Nama kolom diberikan lewat --annotators.
        Kalau diberi lebih dari dua nama, kappa dihitung untuk setiap pasangannya.
Output: CSV berisi pair, n, kappa.
"""
import argparse
import os
from itertools import combinations

import pandas as pd
from sklearn.metrics import cohen_kappa_score

parser = argparse.ArgumentParser()
parser.add_argument("--input", default="example_data/test_set_dummy.csv")
parser.add_argument("--output", default="example_data/output/cohen_kappa.csv")
parser.add_argument("--annotators", nargs="+", default=["ann_1", "ann_2"])
args = parser.parse_args()

df = pd.read_csv(args.input)

rows = []
for a, b in combinations(args.annotators, 2):
    kappa = cohen_kappa_score(df[a], df[b])
    rows.append({"pair": f"{a}-{b}", "n": len(df), "kappa": round(kappa, 4)})

result = pd.DataFrame(rows)
os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
result.to_csv(args.output, index=False)
print(result.to_string(index=False))
