# dataset

Hasil split data anotasi (4500 data dari 10 project Doccano), stratified per `final_label`, seed 42.

| Berkas | Isi |
|---|---|
| `train.csv` | 2880 data |
| `validation.csv` | 720 data |
| `test.csv` | 900 data |
| `annotations.csv` | label ketiga anotator untuk 4500 data, hasil majority voting, dan label final |

Kolom:

| Kolom | Isi |
|---|---|
| `id` | id data di Doccano |
| `text` | teks, sudah dianonimkan |
| `final_label` | label final (majority vote, disagreement diselesaikan anotator keempat) |

Anonimisasi: mention (`@nama`) jadi `@USER`, URL jadi `URL`, email jadi `EMAIL`, nomor telepon jadi `PHONE`.
Dibuat oleh `data_preparation/anonymize_dataset.py`.

Label: `Not_HS`, `HS_NotGB`, `HS_Misogyny_General`, `HS_Misogyny_Sexual`, `AntiMaleViolence_General`,
`AntiMaleViolence_Sexual`.

`annotations.csv` (satu baris per data, tanpa teks; gabungkan dengan berkas split lewat `id`):

| Kolom | Isi |
|---|---|
| `id` | id data di Doccano, sama dengan `id` di berkas split |
| `Package` | nomor paket anotasi (1 sampai 10, lihat `annotation/README.md`) |
| `Ann_1`, `Ann_2`, `Ann_3` | label dari anotator 1, 2, dan 3 |
| `Majority_voting` | label yang dipilih minimal dua anotator, atau `Disagree` bila ketiganya berbeda |
| `Final_label` | label final; untuk `Disagree` ditentukan oleh penulis sebagai anotator keempat |
