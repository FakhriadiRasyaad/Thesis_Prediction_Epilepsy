#!/usr/bin/env python3
"""
Script 5 — Pelatihan Multi-Model & Evaluasi
============================================
Input  : pipeline_output/features_processed.pkl  (dari Script 4)
Output : pipeline_output/model_results.csv
         pipeline_output/models/        — model .pkl per algoritma
         pipeline_output/confusion_matrices/  — PNG per model

Model Classical ML (9):
  Logistic Regression, SVM, Naive Bayes, KNN,
  Decision Tree, LDA, Random Forest, AdaBoost, Bagging

Metrik per model:
  Accuracy, Sensitivity (TPR), Specificity (TNR), F1-Score (macro), ROC-AUC

Skeleton Deep Learning (PyTorch + Keras) tersedia sebagai komentar
di bagian bawah — uncomment setelah install torch/tensorflow.
"""

import pickle
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (RandomForestClassifier, AdaBoostClassifier,
                               BaggingClassifier)
from sklearn.metrics import (accuracy_score, confusion_matrix,
                              f1_score, roc_auc_score)

# ─── Konfigurasi ─────────────────────────────────────────────
BASE_DIR   = Path(r'D:\TUSZ_OUTPUT\Pemisah_EDF')
OUTPUT_DIR = BASE_DIR / 'pipeline_output'
MODEL_DIR  = OUTPUT_DIR / 'models'
CM_DIR     = OUTPUT_DIR / 'confusion_matrices'
MODEL_DIR.mkdir(parents=True, exist_ok=True)
CM_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# ─── Metrik kustom ───────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    y_prob: np.ndarray = None) -> dict:
    """
    Accuracy, Sensitivity (TPR), Specificity (TNR), F1-macro, ROC-AUC.
    Label: 0 = interictal, 1 = preictal.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn = fp = fn = tp = 0

    accuracy    = accuracy_score(y_true, y_pred)
    sensitivity = tp / (tp + fn + 1e-9)   # TPR / Recall kelas 1
    specificity = tn / (tn + fp + 1e-9)   # TNR / Recall kelas 0
    f1          = f1_score(y_true, y_pred, average='macro', zero_division=0)

    if y_prob is not None and len(np.unique(y_true)) > 1:
        try:
            roc_auc = roc_auc_score(y_true, y_prob)
        except Exception:
            roc_auc = float('nan')
    else:
        roc_auc = float('nan')

    return {
        'accuracy':    round(float(accuracy),    4),
        'sensitivity': round(float(sensitivity), 4),
        'specificity': round(float(specificity), 4),
        'f1_macro':    round(float(f1),          4),
        'roc_auc':     round(float(roc_auc),     4),
        # Simpan komponen CM untuk referensi
        'TP': int(tp), 'TN': int(tn), 'FP': int(fp), 'FN': int(fn),
    }


def print_metrics(name: str, m: dict):
    print(f'\n  ── {name}')
    print(f'     Accuracy    : {m["accuracy"]:.4f}')
    print(f'     Sensitivity : {m["sensitivity"]:.4f}  (TPR)')
    print(f'     Specificity : {m["specificity"]:.4f}  (TNR)')
    print(f'     F1-macro    : {m["f1_macro"]:.4f}')
    print(f'     ROC-AUC     : {m["roc_auc"]:.4f}')
    print(f'     CM          : TP={m["TP"]} TN={m["TN"]} '
          f'FP={m["FP"]} FN={m["FN"]}')


# ─── Confusion Matrix plot ────────────────────────────────────

def save_cm_plot(y_true, y_pred, model_name, out_dir):
    cm     = confusion_matrix(y_true, y_pred, labels=[0, 1])
    labels = ['Interictal\n(0)', 'Preictal\n(1)']

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap='Blues')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks([0, 1]); ax.set_xticklabels(labels)
    ax.set_yticks([0, 1]); ax.set_yticklabels(labels, rotation=90, va='center')
    ax.set_xlabel('Predicted', fontsize=10)
    ax.set_ylabel('Actual',    fontsize=10)
    ax.set_title(f'{model_name}', fontsize=11, fontweight='bold', pad=8)

    thresh = cm.max() / 2
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{cm[i,j]:,}', ha='center', va='center',
                    fontsize=13, fontweight='bold',
                    color='white' if cm[i, j] > thresh else 'black')

    fig.tight_layout()
    safe_name = model_name.replace(' ', '_').replace('(', '').replace(')', '')
    fig.savefig(out_dir / f'{safe_name}_cm.png', dpi=120, bbox_inches='tight')
    plt.close(fig)


# ─── Model definitions ───────────────────────────────────────

def get_models():
    return {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, C=1.0,
            random_state=RANDOM_STATE, n_jobs=-1),

        'SVM RBF': SVC(
            kernel='rbf', C=1.0, gamma='scale',
            probability=True, random_state=RANDOM_STATE),

        'Naive Bayes': GaussianNB(),

        'KNN k5': KNeighborsClassifier(
            n_neighbors=5, n_jobs=-1),

        'Decision Tree': DecisionTreeClassifier(
            max_depth=10, random_state=RANDOM_STATE),

        'LDA': LinearDiscriminantAnalysis(),

        'Random Forest': RandomForestClassifier(
            n_estimators=200, max_depth=12,
            n_jobs=-1, random_state=RANDOM_STATE),

        'AdaBoost': AdaBoostClassifier(
            n_estimators=100, random_state=RANDOM_STATE),

        'Bagging': BaggingClassifier(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
    }


# ─── Summary bar chart ───────────────────────────────────────

def save_summary_chart(df_res: pd.DataFrame, out_dir: Path):
    metrics = ['accuracy', 'sensitivity', 'specificity', 'f1_macro', 'roc_auc']
    labels  = ['Accuracy', 'Sensitivity\n(TPR)', 'Specificity\n(TNR)',
                'F1-macro', 'ROC-AUC']

    n_models  = len(df_res)
    n_metrics = len(metrics)
    x = np.arange(n_models)
    width = 0.14
    colors = ['#1565C0', '#2E7D32', '#F57F17', '#6A1B9A', '#B71C1C']

    fig, ax = plt.subplots(figsize=(max(14, n_models * 1.5), 6))
    for i, (m, lbl, clr) in enumerate(zip(metrics, labels, colors)):
        vals = df_res[m].values
        bars = ax.bar(x + i * width, vals, width, label=lbl,
                      color=clr, alpha=0.82)
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.005,
                        f'{v:.2f}', ha='center', va='bottom',
                        fontsize=6.5, rotation=90)

    ax.set_xticks(x + width * (n_metrics - 1) / 2)
    ax.set_xticklabels(df_res['model'], rotation=30, ha='right', fontsize=9)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel('Score', fontsize=10)
    ax.set_title('Perbandingan Performa Model — EEG Seizure Prediction',
                 fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', fontsize=8, ncol=5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.axhline(0.75, color='gray', lw=0.8, ls='--', alpha=0.5,
               label='Target AUC 0.75')

    fig.tight_layout()
    fig.savefig(out_dir / 'model_comparison.png', dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'  Chart disimpan  : model_comparison.png')


# ═══════════════════════════════════════════════════════════════
#  SKELETON DEEP LEARNING
#  Uncomment setelah: pip install torch   atau   pip install tensorflow
# ═══════════════════════════════════════════════════════════════

# ── PyTorch ──────────────────────────────────────────────────
# import torch, torch.nn as nn
# from torch.utils.data import TensorDataset, DataLoader
#
# class CNN1D(nn.Module):
#     def __init__(self, n_feat, n_cls=2):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Unflatten(1, (1, n_feat)),
#             nn.Conv1d(1,  32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
#             nn.MaxPool1d(2),
#             nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
#             nn.AdaptiveAvgPool1d(8), nn.Flatten(),
#             nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.4),
#             nn.Linear(128, n_cls),
#         )
#     def forward(self, x): return self.net(x)
#
# class LSTMNet(nn.Module):
#     def __init__(self, n_feat, hidden=128, n_layers=2, n_cls=2):
#         super().__init__()
#         self.lstm = nn.LSTM(n_feat, hidden, n_layers,
#                             batch_first=True, dropout=0.3)
#         self.fc   = nn.Linear(hidden, n_cls)
#     def forward(self, x):
#         out, _ = self.lstm(x.unsqueeze(1))
#         return self.fc(out[:, -1])
#
# class ResBlock(nn.Module):
#     def __init__(self, ch):
#         super().__init__()
#         self.blk = nn.Sequential(
#             nn.Conv1d(ch, ch, 3, padding=1), nn.BatchNorm1d(ch), nn.ReLU(),
#             nn.Conv1d(ch, ch, 3, padding=1), nn.BatchNorm1d(ch))
#         self.relu = nn.ReLU()
#     def forward(self, x): return self.relu(self.blk(x) + x)
#
# class ResNet1D(nn.Module):
#     def __init__(self, n_feat, n_cls=2):
#         super().__init__()
#         self.stem   = nn.Conv1d(1, 64, 7, padding=3)
#         self.blocks = nn.Sequential(*[ResBlock(64) for _ in range(4)])
#         self.pool   = nn.AdaptiveAvgPool1d(1)
#         self.fc     = nn.Linear(64, n_cls)
#     def forward(self, x):
#         x = torch.relu(self.stem(x.unsqueeze(1)))
#         return self.fc(self.pool(self.blocks(x)).squeeze(-1))
#
# def train_torch_model(model, X_train, y_train, X_test, y_test,
#                       epochs=50, lr=1e-3, batch=64):
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     model  = model.to(device)
#     opt    = torch.optim.Adam(model.parameters(), lr=lr)
#     crit   = nn.CrossEntropyLoss()
#     ds     = TensorDataset(torch.FloatTensor(X_train),
#                            torch.LongTensor(y_train))
#     dl     = DataLoader(ds, batch_size=batch, shuffle=True)
#     model.train()
#     for ep in range(epochs):
#         for xb, yb in dl:
#             xb, yb = xb.to(device), yb.to(device)
#             opt.zero_grad()
#             crit(model(xb), yb).backward()
#             opt.step()
#     model.eval()
#     with torch.no_grad():
#         logits = model(torch.FloatTensor(X_test).to(device))
#         probs  = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
#         preds  = logits.argmax(1).cpu().numpy()
#     return preds, probs

# ── Keras / TensorFlow ───────────────────────────────────────
# import tensorflow as tf
# def build_keras_cnn(n_feat, n_cls=2):
#     inp = tf.keras.Input(shape=(n_feat,))
#     x   = tf.keras.layers.Reshape((n_feat, 1))(inp)
#     x   = tf.keras.layers.Conv1D(32, 5, padding='same', activation='relu')(x)
#     x   = tf.keras.layers.MaxPooling1D(2)(x)
#     x   = tf.keras.layers.Conv1D(64, 3, padding='same', activation='relu')(x)
#     x   = tf.keras.layers.GlobalAveragePooling1D()(x)
#     x   = tf.keras.layers.Dense(128, activation='relu')(x)
#     x   = tf.keras.layers.Dropout(0.4)(x)
#     out = tf.keras.layers.Dense(n_cls, activation='softmax')(x)
#     model = tf.keras.Model(inp, out)
#     model.compile(optimizer='adam',
#                   loss='sparse_categorical_crossentropy',
#                   metrics=['accuracy'])
#     return model


# ─── Main ────────────────────────────────────────────────────

def main():
    print('=' * 60)
    print('  Script 5 — Multi-Model Training & Evaluasi')
    print('=' * 60)

    proc_pkl = OUTPUT_DIR / 'features_processed.pkl'
    if not proc_pkl.exists():
        print(f'  ERROR: {proc_pkl} tidak ditemukan.')
        print('  Jalankan Script 4 terlebih dahulu.')
        return

    with open(proc_pkl, 'rb') as f:
        bundle = pickle.load(f)

    X_train = bundle['X_train']
    y_train = bundle['y_train']
    X_test  = bundle['X_test']
    y_test  = bundle['y_test']

    print(f'  X_train : {X_train.shape} | '
          f'{dict(zip(*np.unique(y_train, return_counts=True)))}')
    print(f'  X_test  : {X_test.shape}  | '
          f'{dict(zip(*np.unique(y_test, return_counts=True))) if len(y_test) > 0 else "empty"}')

    if len(y_test) == 0:
        print('\n  WARN: Test set kosong, evaluasi tidak dapat dilakukan.')
        return

    models  = get_models()
    results = []

    for name, model in models.items():
        print(f'\n  Training: {name}...')
        try:
            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)
            y_prob = None
            if hasattr(model, 'predict_proba'):
                y_prob = model.predict_proba(X_test)[:, 1]
            elif hasattr(model, 'decision_function'):
                raw    = model.decision_function(X_test)
                rng    = raw.max() - raw.min()
                y_prob = (raw - raw.min()) / (rng + 1e-9)

            m = compute_metrics(y_test, y_pred, y_prob)
            print_metrics(name, m)

            save_cm_plot(y_test, y_pred, name, CM_DIR)

            safe = name.replace(' ', '_').replace('(', '').replace(')', '')
            joblib.dump(model, MODEL_DIR / f'{safe}.pkl')

            results.append({'model': name, **{k: v for k, v in m.items()
                                               if k not in ('TP','TN','FP','FN')}})

        except Exception as e:
            print(f'    ERROR: {e}')
            import traceback; traceback.print_exc()
            results.append({'model': name,
                             'accuracy': np.nan, 'sensitivity': np.nan,
                             'specificity': np.nan, 'f1_macro': np.nan,
                             'roc_auc': np.nan})

    # ── Rangkuman ────────────────────────────────────────────
    df_res = (pd.DataFrame(results)
                .sort_values('roc_auc', ascending=False)
                .reset_index(drop=True))

    print('\n')
    print('=' * 72)
    print('  RANGKUMAN HASIL — diurutkan ROC-AUC ↓')
    print('=' * 72)
    print(df_res.to_string(index=False))
    print('=' * 72)

    csv_path = OUTPUT_DIR / 'model_results.csv'
    df_res.to_csv(csv_path, index=False)
    print(f'\n  CSV disimpan    : {csv_path}')

    save_summary_chart(df_res, OUTPUT_DIR)

    print(f'  Model disimpan  : {MODEL_DIR}')
    print(f'  CM disimpan     : {CM_DIR}')
    print('=' * 60)


if __name__ == '__main__':
    main()