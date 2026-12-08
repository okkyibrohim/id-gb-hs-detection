# dataset

Hasil split data anotasi (4500 data dari 10 project Doccano), stratified per `final_label`, seed 42.

| Berkas | Isi |
|---|---|
| `train.csv` | 2880 data |
| `validation.csv` | 720 data |
| `test.csv` | 900 data |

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
