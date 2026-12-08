"""Fungsi bersama untuk train.py dan inference.py."""

import json
import re

import emoji
import pandas as pd
import torch
from transformers import AutoTokenizer, BertTokenizer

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


def load_tokenizer(path, config):
    """AutoTokenizer sudah cukup untuk model IndoLEM dan IndoBERTweet.
    Model IndoNLU hanya punya vocab.txt tanpa tokenizer_class, dan untuk versi lite (ALBERT)
    AutoTokenizer memilih AlbertTokenizer yang tidak menemukan spiece.model, lalu semua kata jadi [UNK].
    Config model IndoNLU karena itu diberi "tokenizer": "bert"."""
    if config.get('tokenizer') == 'bert':
        return BertTokenizer.from_pretrained(path)
    return AutoTokenizer.from_pretrained(path)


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
    # pengaman: kalau tokenizer salah, hampir semua token jadi [UNK] dan training diam-diam sia-sia
    n_token = sum(len(ids) for ids in encoded['input_ids'])
    n_unk = sum(ids.count(tokenizer.unk_token_id) for ids in encoded['input_ids'])
    print(f'{len(texts)} teks, {n_token} token, [UNK] {n_unk / max(n_token, 1):.2%}')
    if n_unk / max(n_token, 1) > 0.2:
        raise ValueError('Lebih dari 20% token jadi [UNK], tokenizer kemungkinan tidak cocok dengan model')
    rows = []
    for i in range(len(df)):
        row = {key: encoded[key][i] for key in encoded.keys()}
        if 'final_label' in df:
            row['labels'] = LABEL2ID[df['final_label'][i]]
        rows.append(row)
    return rows
