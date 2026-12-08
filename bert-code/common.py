"""Fungsi bersama untuk train.py dan inference.py."""

import json
import re

import emoji
import pandas as pd
import torch

LABELS = ['Not_HS', 'HS_NotGB', 'HS_Misogyny_General', 'HS_Misogyny_Sexual',
          'AntiMaleViolence_General', 'AntiMaleViolence_Sexual']
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}


def load_config(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def get_device(config):
    gpu = config['gpu']
    return torch.device('cpu' if gpu == 'cpu' else f'cuda:{gpu}')


def read_csv(path):
    # dtype=str dan keep_default_na=False supaya teks seperti "NA" atau "null" tidak jadi NaN
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def preprocess(text, mode):
    """Penyesuaian teks sebelum tokenisasi. Dataset sendiri tidak diubah."""
    if mode == 'indobertweet':
        # IndoBERTweet dilatih dengan URL jadi HTTPURL, mention jadi @USER, emoji jadi teks.
        # Mention di dataset kita sudah @USER, URL kita ditulis URL.
        text = re.sub(r'\bURL\b', 'HTTPURL', text)
        text = emoji.demojize(text)
    return text


def make_dataset(df, tokenizer, config):
    """Tokenisasi satu split. Kalau ada kolom final_label, ikut dimasukkan sebagai labels."""
    texts = [preprocess(text, config.get('preprocess')) for text in df['text']]
    encoded = tokenizer(texts, truncation=True, max_length=config['max_length'])
    rows = []
    for i in range(len(df)):
        row = {key: encoded[key][i] for key in encoded.keys()}
        if 'final_label' in df:
            row['labels'] = LABEL2ID[df['final_label'][i]]
        rows.append(row)
    return rows
