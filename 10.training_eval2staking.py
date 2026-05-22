#!/usr/bin/env python3
"""
Script 5 — Pelatihan Multi-Model (ML + Deep Learning) & Evaluasi
=================================================================
Input  : pipeline_output/features_processed.pkl  (dari Script 4)
Output : pipeline_output/model_results.csv
         pipeline_output/models/          — model tersimpan (.pkl / .pt / .keras)
         pipeline_output/confusion_matrices/  — PNG per model
         pipeline_output/model_comparison.png

Model Classical ML (9):
  Logistic Regression, SVM RBF, Naive Bayes, KNN,
  Decision Tree, LDA, Random Forest, AdaBoost, Bagging

Model Deep Learning (3):
  CNN-1D    — PyTorch
  LSTM      — PyTorch
  ResNet-1D — PyTorch

Metrik: Accuracy, Sensitivity (TPR), Specificity (TNR), F1-macro, ROC-AUC

Catatan DL:
  Input X shape : (N, n_features) — vektor fitur hasil FastICA
  Semua DL model menggunakan EarlyStopping, epoch max 100,
  Adam optimizer, CrossEntropyLoss.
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
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, confusion_matrix,
                              f1_score, roc_auc_score)

# ─── PyTorch ─────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print('  INFO: PyTorch tidak tersedia. '
          'Install dengan: pip install torch\n'
          '  Model DL akan di-skip.')

# ─── Konfigurasi ─────────────────────────────────────────────
BASE_DIR   = Path(r'D:\TUSZ_OUTPUT\Pemisah_EDF')
OUTPUT_DIR = BASE_DIR / 'pipeline_output'
MODEL_DIR  = OUTPUT_DIR / 'models'
CM_DIR     = OUTPUT_DIR / 'confusion_matrices'
MODEL_DIR.mkdir(parents=True, exist_ok=True)
CM_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# Hyperparameter DL
DL_EPOCHS      = 100
DL_BATCH       = 64
DL_LR          = 1e-3
DL_PATIENCE    = 10      # EarlyStopping patience
DL_VAL_SPLIT   = 0.15    # sebagian train untuk validasi EarlyStopping
DL_HIDDEN      = 128
DL_DROPOUT     = 0.4


# ─── Metrik kustom ───────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    y_prob: np.ndarray = None) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    accuracy    = accuracy_score(y_true, y_pred)
    sensitivity = tp / (tp + fn + 1e-9)
    specificity = tn / (tn + fp + 1e-9)
    f1          = f1_score(y_true, y_pred, average='macro', zero_division=0)
    roc_auc     = float('nan')

    if y_prob is not None and len(np.unique(y_true)) > 1:
        try:
            roc_auc = roc_auc_score(y_true, y_prob)
        except Exception:
            pass

    return {
        'accuracy':    round(float(accuracy),    4),
        'sensitivity': round(float(sensitivity), 4),
        'specificity': round(float(specificity), 4),
        'f1_macro':    round(float(f1),          4),
        'roc_auc':     round(float(roc_auc),     4),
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
    ax.set_title(model_name, fontsize=11, fontweight='bold', pad=8)
    thresh = cm.max() / 2
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{cm[i,j]:,}', ha='center', va='center',
                    fontsize=13, fontweight='bold',
                    color='white' if cm[i, j] > thresh else 'black')
    fig.tight_layout()
    safe = model_name.replace(' ', '_').replace('(','').replace(')','')
    fig.savefig(out_dir / f'{safe}_cm.png', dpi=120, bbox_inches='tight')
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════
#  CLASSICAL ML
# ═══════════════════════════════════════════════════════════════

def get_ml_models():
    return {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, C=1.0,
            random_state=RANDOM_STATE, n_jobs=-1),
        'SVM RBF': SVC(
            kernel='rbf', C=1.0, gamma='scale',
            probability=True, random_state=RANDOM_STATE),
        'Naive Bayes': GaussianNB(),
        'KNN k5': KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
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


# ═══════════════════════════════════════════════════════════════
#  DEEP LEARNING — PyTorch
# ═══════════════════════════════════════════════════════════════

if TORCH_AVAILABLE:

    class CNN1D(nn.Module):
        """
        1-D CNN untuk vektor fitur EEG.
        Input : (batch, n_features)
        Pipeline: reshape → (batch, 1, n_feat) → Conv blocks → FC
        """
        def __init__(self, n_feat: int, n_cls: int = 2,
                     hidden: int = DL_HIDDEN, dropout: float = DL_DROPOUT):
            super().__init__()
            self.n_feat = n_feat
            # Conv blocks — input channel = 1
            self.conv_blocks = nn.Sequential(
                # Blok 1
                nn.Conv1d(1,  32, kernel_size=5, padding=2),
                nn.BatchNorm1d(32), nn.ReLU(),
                nn.MaxPool1d(2),
                # Blok 2
                nn.Conv1d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm1d(64), nn.ReLU(),
                nn.MaxPool1d(2),
                # Blok 3
                nn.Conv1d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm1d(128), nn.ReLU(),
                nn.AdaptiveAvgPool1d(4),   # output length selalu 4
            )
            # FC
            self.fc = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128 * 4, hidden), nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, n_cls),
            )

        def forward(self, x):
            # x: (B, F) → (B, 1, F)
            x = x.view(x.size(0), 1, self.n_feat)
            x = self.conv_blocks(x)
            return self.fc(x)


    class LSTMNet(nn.Module):
        """
        LSTM untuk fitur EEG.
        Input : (batch, n_features) → (batch, 1, n_features) → LSTM → FC
        """
        def __init__(self, n_feat: int, n_cls: int = 2,
                     hidden: int = DL_HIDDEN, n_layers: int = 2,
                     dropout: float = DL_DROPOUT):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=n_feat,
                hidden_size=hidden,
                num_layers=n_layers,
                batch_first=True,
                dropout=dropout if n_layers > 1 else 0.0,
            )
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden // 2), nn.ReLU(),
                nn.Linear(hidden // 2, n_cls),
            )

        def forward(self, x):
            # x: (B, F) → (B, 1, F) — satu timestep
            out, _ = self.lstm(x.unsqueeze(1))
            return self.head(out[:, -1, :])


    class ResBlock1D(nn.Module):
        """Residual block untuk sinyal 1D."""
        def __init__(self, channels: int):
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv1d(channels, channels, kernel_size=3, padding=1),
                nn.BatchNorm1d(channels), nn.ReLU(),
                nn.Conv1d(channels, channels, kernel_size=3, padding=1),
                nn.BatchNorm1d(channels),
            )
            self.relu = nn.ReLU()

        def forward(self, x):
            return self.relu(self.block(x) + x)


    class ResNet1D(nn.Module):
        """
        ResNet-1D untuk vektor fitur EEG.
        Input : (batch, n_features)
        Pipeline: reshape → stem Conv → ResBlocks → AvgPool → FC
        """
        def __init__(self, n_feat: int, n_cls: int = 2,
                     hidden: int = DL_HIDDEN, dropout: float = DL_DROPOUT):
            super().__init__()
            self.n_feat = n_feat

            # Stem — dari (B,1,F) ke (B,64,F//2)
            self.stem = nn.Sequential(
                nn.Conv1d(1, 64, kernel_size=7, padding=3),
                nn.BatchNorm1d(64), nn.ReLU(),
                nn.MaxPool1d(2),
            )
            # Layer 1 — (B,64,F//2)
            self.layer1 = nn.Sequential(
                ResBlock1D(64),
                ResBlock1D(64),
            )
            # Layer 2 — downsample ke (B,128,F//4)
            self.downsample = nn.Sequential(
                nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm1d(128), nn.ReLU(),
            )
            self.layer2 = nn.Sequential(
                ResBlock1D(128),
                ResBlock1D(128),
            )
            # Global avg pool → (B,128,1)
            self.gap  = nn.AdaptiveAvgPool1d(1)
            self.head = nn.Sequential(
                nn.Flatten(),                           # (B,128)
                nn.Dropout(dropout),
                nn.Linear(128, hidden // 2), nn.ReLU(),
                nn.Linear(hidden // 2, n_cls),
            )

        def forward(self, x):
            # x: (B, F) → (B, 1, F)
            x = x.view(x.size(0), 1, self.n_feat)
            x = self.stem(x)
            x = self.layer1(x)
            x = self.downsample(x)
            x = self.layer2(x)
            x = self.gap(x)
            return self.head(x)


    # ── Training loop dengan EarlyStopping ───────────────────

    def train_dl_model(model_class, model_kwargs: dict,
                       X_train: np.ndarray, y_train: np.ndarray,
                       X_test: np.ndarray,
                       model_name: str) -> tuple:
        """
        Train satu DL model.

        Returns
        -------
        y_pred : np.ndarray
        y_prob : np.ndarray  (probabilitas kelas 1)
        history: dict        {train_loss, val_loss per epoch}
        model  : trained nn.Module
        """
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f'     Device : {device}')

        # Split train → train + val untuk EarlyStopping
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train, y_train,
            test_size=DL_VAL_SPLIT,
            stratify=y_train,
            random_state=RANDOM_STATE,
        )

        def to_loader(X, y, shuffle=True):
            ds = TensorDataset(
                torch.FloatTensor(X),
                torch.LongTensor(y),
            )
            return DataLoader(ds, batch_size=DL_BATCH, shuffle=shuffle)

        train_loader = to_loader(X_tr,  y_tr,  shuffle=True)
        val_loader   = to_loader(X_val, y_val, shuffle=False)

        model     = model_class(**model_kwargs).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=DL_LR,
                                     weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5)
        criterion = nn.CrossEntropyLoss()

        best_val_loss  = float('inf')
        best_state     = None
        patience_count = 0
        history        = {'train_loss': [], 'val_loss': []}

        print(f'     Training {DL_EPOCHS} epoch max '
              f'(EarlyStopping patience={DL_PATIENCE})...')

        for epoch in range(1, DL_EPOCHS + 1):
            # ── Train ──────────────────────────────────────
            model.train()
            train_losses = []
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())

            # ── Validate ───────────────────────────────────
            model.eval()
            val_losses = []
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    val_losses.append(criterion(model(xb), yb).item())

            train_loss = np.mean(train_losses)
            val_loss   = np.mean(val_losses)
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)

            scheduler.step(val_loss)

            if epoch % 10 == 0 or epoch == 1:
                print(f'     Ep {epoch:>3}/{DL_EPOCHS} | '
                      f'train={train_loss:.4f} | val={val_loss:.4f}')

            # ── EarlyStopping ──────────────────────────────
            if val_loss < best_val_loss - 1e-4:
                best_val_loss  = val_loss
                best_state     = {k: v.cpu().clone()
                                  for k, v in model.state_dict().items()}
                patience_count = 0
            else:
                patience_count += 1
                if patience_count >= DL_PATIENCE:
                    print(f'     EarlyStopping @ epoch {epoch}')
                    break

        # Restore best weights
        if best_state is not None:
            model.load_state_dict(best_state)

        # ── Inferensi test ─────────────────────────────────
        model.eval()
        with torch.no_grad():
            X_test_t = torch.FloatTensor(X_test).to(device)
            logits   = model(X_test_t)
            probs    = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds    = logits.argmax(dim=1).cpu().numpy()

        return preds, probs, history, model


    def save_dl_loss_curve(history: dict, model_name: str, out_dir: Path):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(history['train_loss'], label='Train Loss', lw=1.5, color='#1565C0')
        ax.plot(history['val_loss'],   label='Val Loss',   lw=1.5, color='#B71C1C',
                linestyle='--')
        ax.set_xlabel('Epoch'); ax.set_ylabel('CrossEntropy Loss')
        ax.set_title(f'{model_name} — Training Curve', fontweight='bold')
        ax.legend(); ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout()
        safe = model_name.replace(' ', '_').replace('-', '')
        fig.savefig(out_dir / f'{safe}_loss_curve.png', dpi=120, bbox_inches='tight')
        plt.close(fig)


# ─── Summary bar chart ───────────────────────────────────────

def save_summary_chart(df_res: pd.DataFrame, out_dir: Path):
    metric_cols = ['accuracy', 'sensitivity', 'specificity', 'f1_macro', 'roc_auc']
    labels_disp = ['Accuracy', 'Sensitivity\n(TPR)', 'Specificity\n(TNR)',
                   'F1-macro', 'ROC-AUC']
    colors      = ['#1565C0', '#2E7D32', '#F57F17', '#6A1B9A', '#B71C1C']

    n_m = len(df_res)
    n_k = len(metric_cols)
    x   = np.arange(n_m)
    w   = 0.14

    # Warna tick: biru=ML, merah=DL, hijau=Ensemble
    type_color_map = {'ML': 'black', 'DL': '#B71C1C', 'Ensemble': '#1B5E20'}
    tick_colors = [type_color_map.get(t, 'black')
                   for t in df_res.get('type', ['ML'] * n_m)]

    fig, ax = plt.subplots(figsize=(max(16, n_m * 1.6), 6))
    for i, (col, lbl, clr) in enumerate(zip(metric_cols, labels_disp, colors)):
        vals = df_res[col].values.astype(float)
        bars = ax.bar(x + i * w, vals, w, label=lbl, color=clr, alpha=0.82)
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.005,
                        f'{v:.2f}', ha='center', va='bottom',
                        fontsize=6, rotation=90)

    ax.set_xticks(x + w * (n_k - 1) / 2)
    ax.set_xticklabels(df_res['model'], rotation=35, ha='right', fontsize=8.5)
    for tick, clr in zip(ax.get_xticklabels(), tick_colors):
        tick.set_color(clr)

    ax.set_ylim(0, 1.22)
    ax.set_ylabel('Score', fontsize=10)
    ax.set_title('Perbandingan Performa Model — EEG Seizure Prediction\n'
                 '(Hitam=ML | Merah=DL | Hijau=Ensemble)',
                 fontsize=11, fontweight='bold')
    ax.axhline(0.75, color='gray', lw=0.8, ls='--', alpha=0.5)
    ax.text(n_m - 0.5, 0.76, 'Target AUC = 0.75', fontsize=8, color='gray')
    ax.legend(loc='upper right', fontsize=8, ncol=5)
    ax.spines[['top', 'right']].set_visible(False)

    # Legend tipe model
    import matplotlib.patches as mpatches
    legend_type = [
        mpatches.Patch(color='black',   label='ML'),
        mpatches.Patch(color='#B71C1C', label='DL'),
        mpatches.Patch(color='#1B5E20', label='Ensemble'),
    ]
    ax.legend(handles=ax.get_legend_handles_labels()[0] + legend_type,
              labels=ax.get_legend_handles_labels()[1] + ['ML','DL','Ensemble'],
              loc='upper right', fontsize=7, ncol=4)

    fig.tight_layout()
    fig.savefig(out_dir / 'model_comparison.png', dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'  Chart disimpan  : model_comparison.png')


# ─── Main ────────────────────────────────────────────────────

def main():
    print('=' * 65)
    print('  Script 5 — Multi-Model Training & Evaluasi (ML + DL)')
    print('=' * 65)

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
        print('\n  WARN: Test set kosong.')
        return

    n_feat = X_train.shape[1]
    results = []

    # ═══════════════════════════════════════════════════════
    #  CLASSICAL ML
    # ═══════════════════════════════════════════════════════
    print('\n' + '─' * 65)
    print('  CLASSICAL ML')
    print('─' * 65)

    for name, model in get_ml_models().items():
        print(f'\n  Training: {name}...')
        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = None
            if hasattr(model, 'predict_proba'):
                y_prob = model.predict_proba(X_test)[:, 1]
            elif hasattr(model, 'decision_function'):
                raw    = model.decision_function(X_test)
                y_prob = (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)

            m = compute_metrics(y_test, y_pred, y_prob)
            print_metrics(name, m)
            save_cm_plot(y_test, y_pred, name, CM_DIR)

            safe = name.replace(' ', '_').replace('(','').replace(')','')
            joblib.dump(model, MODEL_DIR / f'{safe}.pkl')

            results.append({'model': name, 'type': 'ML',
                             **{k: v for k, v in m.items()
                                if k not in ('TP','TN','FP','FN')}})
        except Exception as e:
            print(f'    ERROR: {e}')
            import traceback; traceback.print_exc()
            results.append({'model': name, 'type': 'ML',
                             'accuracy': np.nan, 'sensitivity': np.nan,
                             'specificity': np.nan, 'f1_macro': np.nan,
                             'roc_auc': np.nan})

    # ═══════════════════════════════════════════════════════
    #  DEEP LEARNING
    # ═══════════════════════════════════════════════════════
    if not TORCH_AVAILABLE:
        print('\n  DL di-skip (PyTorch tidak tersedia).')
    else:
        print('\n' + '─' * 65)
        print('  DEEP LEARNING  (PyTorch)')
        print('─' * 65)

        dl_configs = {
            'CNN-1D':    (CNN1D,    {'n_feat': n_feat, 'n_cls': 2,
                                     'hidden': DL_HIDDEN, 'dropout': DL_DROPOUT}),
            'LSTM':      (LSTMNet,  {'n_feat': n_feat, 'n_cls': 2,
                                     'hidden': DL_HIDDEN, 'dropout': DL_DROPOUT}),
            'ResNet-1D': (ResNet1D, {'n_feat': n_feat, 'n_cls': 2,
                                     'hidden': DL_HIDDEN, 'dropout': DL_DROPOUT}),
        }

        for name, (model_cls, kwargs) in dl_configs.items():
            print(f'\n  Training: {name}...')
            try:
                y_pred, y_prob, history, trained_model = train_dl_model(
                    model_cls, kwargs,
                    X_train, y_train, X_test,
                    name,
                )
                m = compute_metrics(y_test, y_pred, y_prob)
                print_metrics(name, m)

                save_cm_plot(y_test, y_pred, name, CM_DIR)
                save_dl_loss_curve(history, name, CM_DIR)

                # Simpan model PyTorch
                torch.save(trained_model.state_dict(),
                           MODEL_DIR / f'{name.replace("-","")}.pt')
                # Simpan juga config untuk load ulang
                joblib.dump({'model_cls': model_cls, 'kwargs': kwargs},
                            MODEL_DIR / f'{name.replace("-","")}_config.pkl')

                results.append({'model': name, 'type': 'DL',
                                 **{k: v for k, v in m.items()
                                    if k not in ('TP','TN','FP','FN')}})
            except Exception as e:
                print(f'    ERROR: {e}')
                import traceback; traceback.print_exc()
                results.append({'model': name, 'type': 'DL',
                                 'accuracy': np.nan, 'sensitivity': np.nan,
                                 'specificity': np.nan, 'f1_macro': np.nan,
                                 'roc_auc': np.nan})

    # ═══════════════════════════════════════════════════════
    #  ENSEMBLE — Hard Voting, Soft Voting, Stacking
    # ═══════════════════════════════════════════════════════
    print('\n' + '─' * 65)
    print('  ENSEMBLE (Hard Voting / Soft Voting / Stacking)')
    print('─' * 65)

    # Kumpulkan model ML yang sudah dilatih (butuh predict_proba → SVM sudah
    # diset probability=True, LDA punya predict_proba)
    # Ambil 5 model terbaik berdasarkan hasil sejauh ini untuk voting
    results_so_far = [r for r in results if not np.isnan(r.get('roc_auc', np.nan))]
    top5_names = [r['model'] for r in
                  sorted(results_so_far, key=lambda x: x['roc_auc'], reverse=True)[:5]]

    # Load kembali model yang sudah disimpan
    ensemble_estimators = []
    for mname in top5_names:
        safe = mname.replace(' ', '_').replace('(','').replace(')','')
        pkl  = MODEL_DIR / f'{safe}.pkl'
        if pkl.exists():
            clf = joblib.load(pkl)
            ensemble_estimators.append((safe, clf))

    if len(ensemble_estimators) < 2:
        print('  WARN: Kurang dari 2 model tersedia untuk ensemble, skip.')
    else:
        print(f'  Estimator voting ({len(ensemble_estimators)}): '
              f'{[e[0] for e in ensemble_estimators]}')

        from sklearn.ensemble import VotingClassifier, StackingClassifier
        from sklearn.linear_model import LogisticRegression as LR_meta

        # ── 1. Hard Voting ───────────────────────────────────
        print('\n  Training: Hard Voting...')
        try:
            hv = VotingClassifier(
                estimators=ensemble_estimators,
                voting='hard',
                n_jobs=-1,
            )
            hv.fit(X_train, y_train)
            yp_hv   = hv.predict(X_test)
            # Hard voting tidak menghasilkan probabilitas langsung,
            # hitung dari rata-rata predict_proba tiap estimator
            try:
                prob_list = []
                for _, est in ensemble_estimators:
                    if hasattr(est, 'predict_proba'):
                        prob_list.append(est.predict_proba(X_test)[:, 1])
                yprob_hv = np.mean(prob_list, axis=0) if prob_list else None
            except Exception:
                yprob_hv = None

            m_hv = compute_metrics(y_test, yp_hv, yprob_hv)
            print_metrics('Hard Voting', m_hv)
            save_cm_plot(y_test, yp_hv, 'Hard Voting', CM_DIR)
            joblib.dump(hv, MODEL_DIR / 'Hard_Voting.pkl')
            results.append({'model': 'Hard Voting', 'type': 'Ensemble',
                             **{k: v for k, v in m_hv.items()
                                if k not in ('TP','TN','FP','FN')}})
        except Exception as e:
            print(f'    ERROR: {e}'); import traceback; traceback.print_exc()
            results.append({'model': 'Hard Voting', 'type': 'Ensemble',
                             'accuracy': np.nan, 'sensitivity': np.nan,
                             'specificity': np.nan, 'f1_macro': np.nan,
                             'roc_auc': np.nan})

        # ── 2. Soft Voting ───────────────────────────────────
        # Filter hanya estimator dengan predict_proba
        soft_estimators = [(n, e) for n, e in ensemble_estimators
                           if hasattr(e, 'predict_proba')]
        print(f'\n  Training: Soft Voting '
              f'({len(soft_estimators)} estimator dengan predict_proba)...')
        if len(soft_estimators) < 2:
            print('  WARN: Kurang dari 2 estimator punya predict_proba, skip.')
        else:
            try:
                sv = VotingClassifier(
                    estimators=soft_estimators,
                    voting='soft',
                    n_jobs=-1,
                )
                sv.fit(X_train, y_train)
                yp_sv    = sv.predict(X_test)
                yprob_sv = sv.predict_proba(X_test)[:, 1]

                m_sv = compute_metrics(y_test, yp_sv, yprob_sv)
                print_metrics('Soft Voting', m_sv)
                save_cm_plot(y_test, yp_sv, 'Soft Voting', CM_DIR)
                joblib.dump(sv, MODEL_DIR / 'Soft_Voting.pkl')
                results.append({'model': 'Soft Voting', 'type': 'Ensemble',
                                 **{k: v for k, v in m_sv.items()
                                    if k not in ('TP','TN','FP','FN')}})
            except Exception as e:
                print(f'    ERROR: {e}'); import traceback; traceback.print_exc()
                results.append({'model': 'Soft Voting', 'type': 'Ensemble',
                                 'accuracy': np.nan, 'sensitivity': np.nan,
                                 'specificity': np.nan, 'f1_macro': np.nan,
                                 'roc_auc': np.nan})

        # ── 3. Stacking ──────────────────────────────────────
        # Base learners: semua ensemble_estimators
        # Meta-learner : Logistic Regression
        print('\n  Training: Stacking (meta=LogisticRegression)...')
        try:
            # Stacking butuh base estimators dengan predict_proba (stack_method='predict_proba')
            # Untuk estimator yang tidak punya predict_proba, gunakan 'predict'
            stacking_estimators = []
            for n, e in ensemble_estimators:
                # Clone estimator agar tidak conflict dengan yang sudah difit
                import copy
                stacking_estimators.append((n, copy.deepcopy(e)))

            meta_lr = LR_meta(
                max_iter=1000,
                C=1.0,
                random_state=RANDOM_STATE,
            )
            stk = StackingClassifier(
                estimators=stacking_estimators,
                final_estimator=meta_lr,
                stack_method='auto',    # pakai predict_proba jika tersedia
                cv=5,                   # 5-fold CV untuk membuat meta-features
                n_jobs=-1,
                passthrough=False,      # hanya pakai output base learner
            )
            stk.fit(X_train, y_train)
            yp_stk    = stk.predict(X_test)
            yprob_stk = stk.predict_proba(X_test)[:, 1]

            m_stk = compute_metrics(y_test, yp_stk, yprob_stk)
            print_metrics('Stacking', m_stk)
            save_cm_plot(y_test, yp_stk, 'Stacking', CM_DIR)
            joblib.dump(stk, MODEL_DIR / 'Stacking.pkl')
            results.append({'model': 'Stacking', 'type': 'Ensemble',
                             **{k: v for k, v in m_stk.items()
                                if k not in ('TP','TN','FP','FN')}})
        except Exception as e:
            print(f'    ERROR: {e}'); import traceback; traceback.print_exc()
            results.append({'model': 'Stacking', 'type': 'Ensemble',
                             'accuracy': np.nan, 'sensitivity': np.nan,
                             'specificity': np.nan, 'f1_macro': np.nan,
                             'roc_auc': np.nan})

    # ═══════════════════════════════════════════════════════
    #  RANGKUMAN
    # ═══════════════════════════════════════════════════════
    df_res = (pd.DataFrame(results)
                .sort_values('roc_auc', ascending=False)
                .reset_index(drop=True))

    print('\n')
    print('=' * 72)
    print('  RANGKUMAN HASIL — diurutkan ROC-AUC ↓')
    print('=' * 72)
    cols_show = ['model', 'type', 'accuracy', 'sensitivity',
                 'specificity', 'f1_macro', 'roc_auc']
    print(df_res[cols_show].to_string(index=False))
    print('=' * 72)

    csv_path = OUTPUT_DIR / 'model_results.csv'
    df_res.to_csv(csv_path, index=False)
    print(f'\n  CSV disimpan    : {csv_path}')

    save_summary_chart(df_res, OUTPUT_DIR)
    print(f'  Model disimpan  : {MODEL_DIR}')
    print(f'  CM/Curves       : {CM_DIR}')
    print('=' * 65)


if __name__ == '__main__':
    main()