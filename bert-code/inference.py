"""
Prediksi test set dengan checkpoint terbaik hasil train.py.
Memakai config yang sama dengan train.py, hasilnya ditulis ke <output_path>/predictions.csv.

Jalankan dari root repo:
    python bert-code/inference.py bert-code/config/indobertweet.json
"""

import sys
from pathlib import Path

import torch
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from common import ID2LABEL, LABELS, get_device, load_config, make_dataset, read_csv


def predict(config):
    device = get_device(config)
    output_path = Path(config['output_path'])
    model_path = output_path / 'best_model'

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device).eval()

    df = read_csv(config['data']['test'])
    rows = make_dataset(df, tokenizer, config)
    loader = DataLoader(rows, batch_size=config['batch_size'], collate_fn=DataCollatorWithPadding(tokenizer))

    preds, confidences = [], []
    with torch.inference_mode():
        for batch in tqdm(loader, desc='inference'):
            batch = {key: value.to(device) for key, value in batch.items() if key != 'labels'}
            probs = model(**batch).logits.softmax(dim=1)
            confidence, label = probs.max(dim=1)
            preds += label.tolist()
            confidences += confidence.tolist()

    df['predicted_label'] = [ID2LABEL[i] for i in preds]
    df['confidence'] = confidences
    df.to_csv(output_path / 'predictions.csv', index=False)
    print(f'{len(df)} prediksi disimpan di {output_path / "predictions.csv"}')
    print(classification_report(df['final_label'], df['predicted_label'], labels=LABELS, digits=3, zero_division=0))


if __name__ == '__main__':
    predict(load_config(sys.argv[1]))
