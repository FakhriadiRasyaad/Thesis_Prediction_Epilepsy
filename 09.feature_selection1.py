#!/usr/bin/env python3
"""
Script 4 — Feature Selection, Balancing, & Dimensionality Reduction
=====================================================================
Input  : pipeline_output/features.pkl  (dari Script 3)
Output : pipeline_output/features_processed.pkl
         pipeline_output/selected_features.txt

Pipeline:
  1. Split train/test berdasarkan patient_id (no leakage)
  2. StandardScaler
  3. RFE dengan RandomForest → pilih N_FEATURES_SELECT fitur terbaik
  4. SMOTE hanya pada data TRAIN
  5. FastICA reduksi dimensi pada data post-SMOTE
"""

import pickle
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.decomposition import FastICA
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

# ─── Konfigurasi ─────────────────────────────────────────────
BASE_DIR   = Path(r'D:\TUSZ_OUTPUT\Pemisah_EDF')
OUTPUT_DIR = BASE_DIR / 'pipeline_output'

N_FEATURES_SELECT = 80    # jumlah fitur setelah RFE
N_ICA_COMPONENTS  = 40    # komponen FastICA
RANDOM_STATE      = 42
N_JOBS            = -1


# ─── Split berdasarkan patient_id ────────────────────────────

def split_by_patient(df: pd.DataFrame, split_info: dict):
    train_patients = set(split_info['train_patients'])
    test_patients  = set(split_info['test_patients'])

    # Pasien yang tidak ada di split_info → masukkan train
    all_in_data    = set(df['patient_id'].unique())
    unregistered   = all_in_data - train_patients - test_patients
    if unregistered:
        print(f'  INFO: {len(unregistered)} pasien tidak ada di split_info, '
              f'dimasukkan ke train.')
        train_patients |= unregistered

    df_train = df[df['patient_id'].isin(train_patients)].copy()
    df_test  = df[df['patient_id'].isin(test_patients)].copy()
    return df_train, df_test


# ─── Main ────────────────────────────────────────────────────

def main():
    print('=' * 60)
    print('  Script 4 — Feature Selection, SMOTE, FastICA')
    print('=' * 60)

    feat_pkl = OUTPUT_DIR / 'features.pkl'
    if not feat_pkl.exists():
        print(f'  ERROR: {feat_pkl} tidak ditemukan.')
        print('  Jalankan Script 3 terlebih dahulu.')
        return

    with open(feat_pkl, 'rb') as f:
        bundle = pickle.load(f)

    df        = bundle['df']
    feat_cols = bundle['feat_cols']
    split     = bundle['split']

    print(f'  Total sampel : {len(df)}')
    print(f'  Total fitur  : {len(feat_cols)}')
    print(f'  Label dist   : {df["label"].value_counts().to_dict()}')

    # ── 0. Train / Test split ────────────────────────────────
    df_train, df_test = split_by_patient(df, split)
    print(f'\n  Train : {len(df_train)} sampel | '
          f'{df_train["label"].value_counts().to_dict()}')
    print(f'  Test  : {len(df_test)} sampel  | '
          f'{df_test["label"].value_counts().to_dict()}')

    if df_test.empty:
        print('  WARN: Test set kosong! Semua pasien masuk train.')

    X_train = df_train[feat_cols].values.astype(np.float32)
    y_train = df_train['label'].values
    X_test  = df_test[feat_cols].values.astype(np.float32)  if not df_test.empty else np.empty((0, len(feat_cols)))
    y_test  = df_test['label'].values                        if not df_test.empty else np.array([])

    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    X_test  = np.nan_to_num(X_test,  nan=0.0, posinf=0.0, neginf=0.0)

    # ── 1. StandardScaler ────────────────────────────────────
    print('\n  [1] StandardScaler...')
    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test) if len(X_test) > 0 else X_test

    # ── 2. RFE ───────────────────────────────────────────────
    n_select = min(N_FEATURES_SELECT, len(feat_cols))
    print(f'\n  [2] RFE → memilih {n_select} dari {len(feat_cols)} fitur...')
    print('      (RandomForest estimator, step=20 — estimasi 2–5 menit)')

    rf_est = RandomForestClassifier(
        n_estimators=100, max_depth=8,
        n_jobs=N_JOBS, random_state=RANDOM_STATE,
    )
    rfe = RFE(estimator=rf_est, n_features_to_select=n_select,
              step=20, verbose=1)
    rfe.fit(X_train_sc, y_train)

    X_train_rfe = rfe.transform(X_train_sc)
    X_test_rfe  = rfe.transform(X_test_sc) if len(X_test_sc) > 0 else np.empty((0, n_select))

    selected_cols = [feat_cols[i] for i, s in enumerate(rfe.support_) if s]
    print(f'      Fitur terpilih : {len(selected_cols)}')

    sel_path = OUTPUT_DIR / 'selected_features.txt'
    with open(sel_path, 'w') as f:
        f.write('\n'.join(selected_cols))
    print(f'      Disimpan       : {sel_path}')

    # ── 3. SMOTE (train only) ─────────────────────────────────
    print(f'\n  [3] SMOTE — menyeimbangkan data latih...')
    dist_before = dict(zip(*np.unique(y_train, return_counts=True)))
    print(f'      Sebelum : {dist_before}')

    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_sm, y_train_sm = smote.fit_resample(X_train_rfe, y_train)

    dist_after = dict(zip(*np.unique(y_train_sm, return_counts=True)))
    print(f'      Setelah : {dist_after}')
    print(f'      X_train_sm : {X_train_sm.shape}')

    # ── 4. FastICA ────────────────────────────────────────────
    n_ica = min(N_ICA_COMPONENTS,
                X_train_sm.shape[1],
                X_train_sm.shape[0] - 1)
    print(f'\n  [4] FastICA → {n_ica} komponen...')

    ica = FastICA(n_components=n_ica, random_state=RANDOM_STATE,
                  max_iter=500, tol=0.01)
    X_train_ica = ica.fit_transform(X_train_sm)
    X_test_ica  = ica.transform(X_test_rfe) if len(X_test_rfe) > 0 else np.empty((0, n_ica))

    print(f'      X_train_ica : {X_train_ica.shape}')
    print(f'      X_test_ica  : {X_test_ica.shape}')

    # ── Simpan ────────────────────────────────────────────────
    out_pkl = OUTPUT_DIR / 'features_processed.pkl'
    with open(out_pkl, 'wb') as f:
        pickle.dump({
            # Siap training
            'X_train':       X_train_ica,
            'y_train':       y_train_sm,
            'X_test':        X_test_ica,
            'y_test':        y_test,

            # Intermediate (setelah RFE, sebelum SMOTE) — untuk analisis
            'X_train_rfe':   X_train_rfe,
            'y_train_orig':  y_train,
            'X_test_rfe':    X_test_rfe,

            # Transformer (untuk inference data baru)
            'scaler':        scaler,
            'rfe':           rfe,
            'ica':           ica,
            'selected_cols': selected_cols,
            'feat_cols':     feat_cols,

            # Metadata pasien
            'train_patients': split['train_patients'],
            'test_patients':  split['test_patients'],
            'df_train_meta':  df_train[['patient_id', 'session_id',
                                         'seg_global', 'label',
                                         'has_ictal', 'onset_s']].reset_index(drop=True),
            'df_test_meta':   df_test[['patient_id', 'session_id',
                                        'seg_global', 'label',
                                        'has_ictal', 'onset_s']].reset_index(drop=True)
                              if not df_test.empty else pd.DataFrame(),
        }, f)

    print(f'\n  Disimpan : {out_pkl}')
    print()
    print('  RINGKASAN:')
    print(f'    Fitur awal           : {len(feat_cols)}')
    print(f'    Fitur setelah RFE    : {len(selected_cols)}')
    print(f'    Sampel train (raw)   : {len(y_train)}')
    print(f'    Sampel train (SMOTE) : {len(y_train_sm)}')
    print(f'    Komponen FastICA     : {n_ica}')
    print(f'    X_train final        : {X_train_ica.shape}')
    print(f'    X_test  final        : {X_test_ica.shape}')
    print('=' * 60)


if __name__ == '__main__':
    main()