"""Membuat data anotasi dummy untuk mencoba skrip di repo ini.

Menghasilkan dua berkas:
  annotations_dummy.csv : 10 project, tiap item dilabeli tiga anotator (untuk agregasi dan Fleiss)
  test_set_dummy.csv    : 150 item dilabeli dua anotator (untuk Cohen)

Teks dan label sepenuhnya buatan, bukan tweet asli. Label benar diundi dengan distribusi
tidak seimbang, lalu tiap anotator mengikuti label benar dengan peluang tertentu.
Peluang project P07 sengaja dibuat lebih rendah supaya terlihat kalau ada project dengan kappa kecil.

Contoh: python example_data/make_dummy_data.py --n 1000
"""
import argparse

import numpy as np
import pandas as pd

LABELS = [
    "Not_HS",
    "HS_NotGB",
    "HS_Misogyny_General",
    "HS_Misogyny_Sexual",
    "AntiMaleViolence_General",
    "AntiMaleViolence_Sexual",
]
LABEL_PROBS = [0.40, 0.20, 0.15, 0.10, 0.08, 0.07]
PROJECTS = [f"P{i:02d}" for i in range(1, 11)]
AGREE_PROB = 0.8
AGREE_PROB_P07 = 0.55
TEST_SIZE = 150

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=1000)
parser.add_argument("--output", default="example_data/annotations_dummy.csv")
parser.add_argument("--test-output", default="example_data/test_set_dummy.csv")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

rng = np.random.default_rng(args.seed)


def annotate(true_labels, agree_prob):
    """Label seorang anotator: mengikuti label benar dengan peluang agree_prob, selain itu acak."""
    random_labels = rng.choice(LABELS, size=len(true_labels))
    follows_true = rng.random(len(true_labels)) < agree_prob
    return np.where(follows_true, true_labels, random_labels)


# project utama, 3 anotator
true_labels = rng.choice(LABELS, size=args.n, p=LABEL_PROBS)
projects = [PROJECTS[i % len(PROJECTS)] for i in range(args.n)]

df = pd.DataFrame({
    "id": [f"D{i:05d}" for i in range(1, args.n + 1)],
    "project": projects,
    "text": [f"contoh teks dummy nomor {i}" for i in range(1, args.n + 1)],
})
agree = np.where(df["project"] == "P07", AGREE_PROB_P07, AGREE_PROB)
for ann in ["ann_1", "ann_2", "ann_3"]:
    df[ann] = annotate(true_labels, agree)

df.to_csv(args.output, index=False)
print(f"{len(df)} baris ditulis ke {args.output}")

# test set, 2 anotator
test_true = rng.choice(LABELS, size=TEST_SIZE, p=LABEL_PROBS)
test = pd.DataFrame({
    "id": [f"T{i:03d}" for i in range(1, TEST_SIZE + 1)],
    "text": [f"contoh teks test dummy nomor {i}" for i in range(1, TEST_SIZE + 1)],
    "ann_1": annotate(test_true, AGREE_PROB),
    "ann_2": annotate(test_true, AGREE_PROB),
})
test.to_csv(args.test_output, index=False)
print(f"{len(test)} baris ditulis ke {args.test_output}")
