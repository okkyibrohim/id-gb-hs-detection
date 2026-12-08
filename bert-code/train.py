"""
Fine-tune model BERT untuk klasifikasi 6 label dan simpan checkpoint terbaik.
Checkpoint dipilih dari macro-F1 pada validation set.

Jalankan dari root repo:
    python bert-code/train.py bert-code/config/indobertweet.json
"""

import json
import sys
from pathlib import Path

import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, set_seed

from common import ID2LABEL, LABEL2ID, get_device, load_config, make_dataset, read_csv


def run_epoch(model, loader, device, optimizer=None, max_norm=10):
    training = optimizer is not None
    model.train(training)
    total_loss, labels, preds = 0.0, [], []
    for batch in tqdm(loader, desc='train' if training else 'validation'):
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.set_grad_enabled(training):
            output = model(**batch)
        if training:
            optimizer.zero_grad()
            output.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()
        total_loss += output.loss.item() * len(batch['labels'])
        labels += batch['labels'].tolist()
        preds += output.logits.argmax(dim=1).tolist()
    ids = list(ID2LABEL)
    return {
        'loss': total_loss / len(labels),
        'macro_f1': f1_score(labels, preds, labels=ids, average='macro', zero_division=0),
        'weighted_f1': f1_score(labels, preds, labels=ids, average='weighted', zero_division=0),
    }


def train(config):
    set_seed(config['seed'])
    device = get_device(config)
    output_path = Path(config['output_path'])
    if output_path.exists():
        raise FileExistsError(f'{output_path} sudah ada, hapus atau ganti output_path')

    tokenizer = AutoTokenizer.from_pretrained(config['model'])
    model = AutoModelForSequenceClassification.from_pretrained(
        config['model'], num_labels=len(ID2LABEL), id2label=ID2LABEL, label2id=LABEL2ID
    ).to(device)

    collator = DataCollatorWithPadding(tokenizer)
    train_rows = make_dataset(read_csv(config['data']['train']), tokenizer, config)
    val_rows = make_dataset(read_csv(config['data']['validation']), tokenizer, config)
    train_loader = DataLoader(train_rows, batch_size=config['batch_size'], shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_rows, batch_size=config['batch_size'], collate_fn=collator)

    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    output_path.mkdir(parents=True)
    (output_path / 'train_config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')

    best_f1, best_epoch, history = -1, 0, []
    for epoch in range(1, config['epoch'] + 1):
        train_metrics = run_epoch(model, train_loader, device, optimizer, config['max_norm'])
        val_metrics = run_epoch(model, val_loader, device)
        history.append({'epoch': epoch, 'train': train_metrics, 'validation': val_metrics})
        print(f"Epoch {epoch}: train loss={train_metrics['loss']:.4f}, "
              f"validation macro-F1={val_metrics['macro_f1']:.4f}, "
              f"weighted-F1={val_metrics['weighted_f1']:.4f}")
        if val_metrics['macro_f1'] > best_f1:
            best_f1, best_epoch = val_metrics['macro_f1'], epoch
            model.save_pretrained(output_path / 'best_model')
            tokenizer.save_pretrained(output_path / 'best_model')
        elif epoch - best_epoch >= config['early_stop']:
            print(f'Early stopping: tidak membaik selama {config["early_stop"]} epoch')
            break

    result = {'best_epoch': best_epoch, 'validation_macro_f1': best_f1, 'history': history}
    (output_path / 'training_history.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f'Checkpoint terbaik: epoch {best_epoch}, validation macro-F1={best_f1:.4f}')
    print(f'Disimpan di {output_path / "best_model"}')


if __name__ == '__main__':
    train(load_config(sys.argv[1]))
