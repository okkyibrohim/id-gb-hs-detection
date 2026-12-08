from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import classification_report, confusion_matrix, f1_score

LABELS = ['Not_HS', 'HS_NotGB', 'HS_Misogyny_General', 'HS_Misogyny_Sexual',
          'AntiMaleViolence_General', 'AntiMaleViolence_Sexual']
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
IDS = list(range(len(LABELS)))
BOOTSTRAP_REPEATS = 2000
SEED = 42
OUTPUT = Path('result/evaluation')


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_predictions(path, test):
    df = read_csv(path)
    if not df[['id', 'final_label']].equals(test[['id', 'final_label']]):
        raise ValueError(f'Baris prediksi tidak sama dengan test set: {path}')
    return df['predicted_label'].map(LABEL2ID).to_numpy()


def bootstrap_macro_f1(labels, predictions):
    """Ambil sampel ulang baris test per kelas (jumlah tiap kelas tetap).
    Baris yang sama dipakai untuk semua model, jadi selisih antar model berpasangan."""
    rng = np.random.default_rng(SEED)
    pools = [np.flatnonzero(labels == i) for i in IDS]
    n = len(LABELS)
    scores = np.empty((BOOTSTRAP_REPEATS, len(predictions)))
    for r in range(BOOTSTRAP_REPEATS):
        rows = np.concatenate([rng.choice(pool, size=len(pool)) for pool in pools])
        for m, predicted in enumerate(predictions):
            counts = np.bincount(n * labels[rows] + predicted[rows], minlength=n * n).reshape(n, n)
            # F1 per kelas = 2TP / (2TP + FP + FN)
            scores[r, m] = np.mean(2 * counts.diagonal() / (counts.sum(axis=0) + counts.sum(axis=1)))
    return scores


def main():
    test = read_csv('dataset/test.csv')
    train = read_csv('dataset/train.csv')
    labels = test['final_label'].map(LABEL2ID).to_numpy()
    files = sorted(Path('result').glob('*/predictions.csv'))
    names = [path.parent.name for path in files]
    predictions = [load_predictions(path, test) for path in files]
    scores = bootstrap_macro_f1(labels, predictions)

    # teks test yang sama persis dengan teks di train, sebagai pemeriksaan kebocoran
    no_overlap = ~test['text'].isin(set(train['text'])).to_numpy()
    print(f'{len(files)} model: {", ".join(names)}')
    print(f'{(~no_overlap).sum()} dari {len(test)} teks test juga ada di train\n')

    OUTPUT.mkdir(parents=True, exist_ok=True)
    metrics, per_class = [], {}
    for m, (name, predicted) in enumerate(zip(names, predictions)):
        report = classification_report(labels, predicted, labels=IDS, target_names=LABELS,
                                       output_dict=True, zero_division=0)
        low, high = np.quantile(scores[:, m], [0.025, 0.975])
        metrics.append({
            'model': name,
            'accuracy': (labels == predicted).mean(),
            'macro_f1': report['macro avg']['f1-score'],
            'ci_low': low,
            'ci_high': high,
            'weighted_f1': report['weighted avg']['f1-score'],
            'macro_f1_tanpa_overlap': f1_score(labels[no_overlap], predicted[no_overlap], labels=IDS,
                                               average='macro', zero_division=0),
        })
        per_class[name] = {label: report[label]['f1-score'] for label in LABELS}
        model_dir = OUTPUT / name
        model_dir.mkdir(exist_ok=True)
        pd.DataFrame(report).T.drop('accuracy').to_csv(model_dir / 'classification_report.csv')
        counts = confusion_matrix(labels, predicted, labels=IDS)
        pd.DataFrame(counts, index=LABELS, columns=LABELS).to_csv(model_dir / 'confusion_counts.csv')

    metrics = pd.DataFrame(metrics).sort_values('macro_f1', ascending=False)
    metrics.to_csv(OUTPUT / 'metrics.csv', index=False)
    per_class = pd.DataFrame(per_class)
    per_class.to_csv(OUTPUT / 'per_class_f1.csv')
    print(metrics.round(3).to_string(index=False))
    print()
    print(per_class.round(3).to_string())

    pairs = []
    for i, j in combinations(range(len(names)), 2):
        low, high = np.quantile(scores[:, i] - scores[:, j], [0.025, 0.975])
        a_only = int(((predictions[i] == labels) & (predictions[j] != labels)).sum())
        b_only = int(((predictions[j] == labels) & (predictions[i] != labels)).sum())
        p_value = binomtest(a_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
        macro = metrics.set_index('model')['macro_f1']
        pairs.append({
            'model_a': names[i], 'model_b': names[j],
            'selisih_macro_f1': macro[names[i]] - macro[names[j]],
            'ci_low': low, 'ci_high': high,
            'a_benar_b_salah': a_only, 'a_salah_b_benar': b_only,
            'mcnemar_p': p_value,
        })
    if pairs:
        pairs = pd.DataFrame(pairs)
        pairs.to_csv(OUTPUT / 'paired_comparisons.csv', index=False)
        print()
        print(pairs.round(4).to_string(index=False))
    print(f'\nDisimpan di {OUTPUT}')


if __name__ == '__main__':
    main()
