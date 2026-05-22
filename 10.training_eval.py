#!/usr/bin/env python3
"""
Script 5 — Pelatihan Multi-Model & Evaluasi
============================================
Input  : pipeline_output/features_processed.pkl  (dari Script 4)
Output : pipeline_output/model_results.csv
         pipeline_output/models/  (model tersimpan)
         pipeline_output/confusion_matrices/  (PNG per model)

Model Classical ML:
  Logistic Regression, SVM, Naive Bayes, KNN,
  Decision Tree, LDA, Random Forest, AdaBoost, Bagging

Model Deep Learning (skeleton PyTorch + Keras/TF):
  CNN, LSTM, ResNet-1D

Metrik: Accuracy, Sensitivity (TPR), Specificity (TNR), F1-Score, ROC-AUC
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

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (RandomForestClassifier, AdaBoostClassifier,
                               BaggingClassifier)
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                              roc_auc_score, classification_report)
import joblib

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
    Hitung: Accuracy, Sensitivity (TPR), Specificity (TNR),
            F1-Score (macro), ROC-AUC.
    """
    cm  = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    accuracy    = accuracy_score(y_true, y_pred)
    sensitivity = tp / (tp + fn + 1e-9)   # TPR / Recall
    specificity = tn / (tn + fp + 1e-9)   # TNR
    f1          = f1_score(y_true, y_pred, average='macro', zero_division=0)

    if y_prob is not None:
        try:
            roc_auc = roc_auc_score(y_true, y_prob)
        except Exception:
            roc_auc = float('nan')
    else:
        roc_auc = float('nan')

    return {
        'accuracy':    round(accuracy,    4),
        'sensitivity': round(sensitivity, 4),   # TPR
        'specificity': round(specificity, 4),   # TNR
        'f1_macro':    round(f1,          4),
        'roc_auc':     round(roc_auc,     4),
    }


def print_metrics(name: str, metrics: dict):
    print(f'\n  ── {name} ──')
    print(f'     Accuracy    : {metrics["accuracy"]:.4f}')
    print(f'     Sensitivity : {metrics["sensitivity"]:.4f}  (TPR)')
    print(f'     Specificity : {metrics["specificity"]:.4f}  (TNR)')
    print(f'     F1-Score    : {metrics["f1_macro"]:.4f}  (macro)')
    print(f'     ROC-AUC     : {metrics["roc_auc"]:.4f}')


# ─── Confusion Matrix Plot ────────────────────────────────────

def save_confusion_matrix(y_true, y_pred, model_name, out_dir):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.colorbar(im, ax=ax)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(['Interictal (0)', 'Preictal (1)'])
    ax.set_yticklabels(['Interictal (0)', 'Preictal (1)'])
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    ax.set_title(f'Confusion Matrix — {model_name}')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color='white' if cm[i, j] > cm.max() / 2 else 'black',
                    fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(out_dir / f'{model_name.replace(" ", "_")}_cm.png',
                dpi=120, bbox_inches='tight')
    plt.close(fig)


# ─── Classical ML Models ─────────────────────────────────────

def get_classical_models():
    return {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE, n_jobs=-1),

        'SVM (RBF)': SVC(
            kernel='rbf', C=1.0, gamma='scale',
            probability=True, random_state=RANDOM_STATE),

        'Naive Bayes': GaussianNB(),

        'KNN (k=5)': KNeighborsClassifier(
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


# ─── Deep Learning Skeleton ──────────────────────────────────
#
#   Bagian ini adalah SKELETON — uncomment dan install PyTorch / TensorFlow
#   sebelum menjalankan. Script ini tidak memerlukan DL untuk berjalan.
#
# ── PyTorch CNN ──────────────────────────────────────────────
# import torch
# import torch.nn as nn
#
# class CNN1D(nn.Module):
#     """1-D CNN untuk fitur EEG (input: batch × n_features)."""
#     def __init__(self, n_features: int, n_classes: int = 2):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Unflatten(1, (1, n_features)),          # (B, 1, F)
#             nn.Conv1d(1, 32, kernel_size=5, padding=2),
#             nn.BatchNorm1d(32), nn.ReLU(),
#             nn.MaxPool1d(2),
#             nn.Conv1d(32, 64, kernel_size=3, padding=1),
#             nn.BatchNorm1d(64), nn.ReLU(),
#             nn.AdaptiveAvgPool1d(8),
#             nn.Flatten(),
#             nn.Linear(64 * 8, 128), nn.ReLU(), nn.Dropout(0.4),
#             nn.Linear(128, n_classes),
#         )
#     def forward(self, x): return self.net(x)
#
# ── PyTorch LSTM ─────────────────────────────────────────────
# class LSTMClassifier(nn.Module):
#     """LSTM untuk fitur temporal EEG."""
#     def __init__(self, n_features: int, hidden: int = 128,
#                  n_layers: int = 2, n_classes: int = 2):
#         super().__init__()
#         self.lstm = nn.LSTM(n_features, hidden, n_layers,
#                             batch_first=True, dropout=0.3)
#         self.fc   = nn.Linear(hidden, n_classes)
#     def forward(self, x):
#         x, _ = self.lstm(x.unsqueeze(1))   # (B, 1, F)
#         return self.fc(x[:, -1, :])
#
# ── PyTorch ResNet-1D ────────────────────────────────────────
# class ResBlock1D(nn.Module):
#     def __init__(self, ch):
#         super().__init__()
#         self.block = nn.Sequential(
#             nn.Conv1d(ch, ch, 3, padding=1),
#             nn.BatchNorm1d(ch), nn.ReLU(),
#             nn.Conv1d(ch, ch, 3, padding=1),
#             nn.BatchNorm1d(ch),
#         )
#         self.relu = nn.ReLU()
#     def forward(self, x): return self.relu(self.block(x) + x)
#
# class ResNet1D(nn.Module):
#     def __init__(self, n_features: int, n_classes: int = 2):
#         super().__init__()
#         self.stem   = nn.Conv1d(1, 64, 7, padding=3)
#         self.blocks = nn.Sequential(*[ResBlock1D(64) for _ in range(4)])
#         self.pool   = nn.AdaptiveAvgPool1d(1)
#         self.fc     = nn.Linear(64, n_classes)
#     def forward(self, x):
#         x = x.unsqueeze(1)
#         x = torch.relu(self.stem(x))
#         x = self.blocks(x)
#         x = self.pool(x).squeeze(-1)
#         return self.fc(x)
#
# ── Keras/TF CNN (alternatif) ────────────────────────────────
# from tensorflow import keras
# def build_keras_cnn(n_features: int, n_classes: int = 2):
#     inp = keras.Input(shape=(n_features,))
#     x   = keras.layers.Reshape((n_features, 1))(inp)
#     x   = keras.layers.Conv1D(32, 5, padding='same', activation='relu')(x)
#     x   = keras.layers.MaxPooling1D(2)(x)
#     x   = keras.layers.Conv1D(64, 3, padding='same', activation='relu')(x)
#     x   = keras.layers.GlobalAveragePooling1D()(x)
#     x   = keras.layers.Dense(128, activation='relu')(x)
#     x   = keras.layers.Dropout(0.4)(x)
#     out = keras.layers.Dense(n_classes, activation='softmax')(x)
#     model = keras.Model(inp, out)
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

    print(f'  X_train: {X_train.shape} | y_train dist: '
          f'{dict(zip(*np.unique(y_train, return_counts=True)))}')
    print(f'  X_test : {X_test.shape}  | y_test dist : '
          f'{dict(zip(*np.unique(y_test, return_counts=True)))}')

    models  = get_classical_models()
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
                raw = model.decision_function(X_test)
                y_prob = (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)

            metrics = compute_metrics(y_test, y_pred, y_prob)
            print_metrics(name, metrics)

            # Simpan confusion matrix
            save_confusion_matrix(y_test, y_pred, name, CM_DIR)

            # Simpan model
            model_path = MODEL_DIR / f'{name.replace(" ", "_")}.pkl'
            joblib.dump(model, model_path)

            results.append({'model': name, **metrics})

        except Exception as e:
            print(f'    ERROR: {e}')
            results.append({'model': name,
                            'accuracy': float('nan'), 'sensitivity': float('nan'),
                            'specificity': float('nan'), 'f1_macro': float('nan'),
                            'roc_auc': float('nan')})

    # ── Tampilkan tabel rangkuman ─────────────────────────────
    df_res = pd.DataFrame(results)
    df_res = df_res.sort_values('roc_auc', ascending=False).reset_index(drop=True)

    print('\n')
    print('=' * 70)
    print('  RANGKUMAN HASIL EVALUASI (diurutkan ROC-AUC)')
    print('=' * 70)
    print(df_res.to_string(index=False))
    print('=' * 70)

    # Simpan
    csv_path = OUTPUT_DIR / 'model_results.csv'
    df_res.to_csv(csv_path, index=False)
    print(f'\n  Hasil disimpan: {csv_path}')
    print(f'  Model disimpan: {MODEL_DIR}')
    print(f'  CM disimpan   : {CM_DIR}')
    print('=' * 60)


if __name__ == '__main__':
    main()