# annotation

`inter_annotator_agreement.csv`: kesepakatan antaranotator per paket anotasi.

| Kolom | Isi |
|---|---|
| `Package` | nomor paket (1 sampai 10), `All` untuk seluruh 4500 data |
| `Ann_1 vs Ann_2`, `Ann_1 vs Ann_3`, `Ann_2 vs Ann_3` | Cohen's kappa antara dua anotator |
| `Fleiss` | Fleiss' kappa ketiga anotator |

Paket:

| Paket | Sumber | Jumlah | Label |
|---|---|---|---|
| 1 | IDHSMultiLabel (Ibrohim & Budi, 2019), tweet berlabel HS_Gender | 306 | 4 label berbasis gender |
| 2 | Indonesian hate speech superset (Tonneau dkk., 2024), subset Instagram berlabel hate speech | 286 | 5 label (tanpa `Not_HS`) |
| 3 | IndoToxic2024 (Susanto dkk., 2024), teks yang ditandai sexually explicit oleh minimal satu anotator | 231 | 6 label |
| 4 sampai 10 | hasil scraping X (Twitter) dengan kata kunci misogini dan anti-laki-laki | 3677 | 6 label |

Label per data ada di `dataset/annotations.csv`. Dihitung dengan `cohen_kappa_score` (scikit-learn) dan rumus Fleiss' kappa
yang sama dengan `data_annotation/fleiss_kappa.py`.
