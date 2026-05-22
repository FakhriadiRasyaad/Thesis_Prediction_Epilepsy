#!/usr/bin/env python3
"""
Script 4 — Feature Selection, Balancing, & Dimensionality Reduction
=====================================================================
Input  : pipeline_output/features.pkl  (dari Script 3)
Output : pipeline_output/features_processed.pkl
         pipeline_output/selected_features.txt

Pipeline:
  1. Train/Test split berdasarkan patient_id (GroupShuffleSplit dari Script 1)
  2. RFE (Recursive Feature Elimination) dengan RandomForest estimator
     → seleksi fitur optimal dari 260 fitur
  3. SMOTE untuk menyeimbangkan kelas 0 dan 1 pada data TRAIN saja
  4. FastICA untuk reduksi dimensi pada fitur yang telah di-SMOTE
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

N_FEATURES_SELECT = 80     # jumlah fitur setelah RFE (dari ~260)
N_ICA_COMPONENTS  = 40     # jumlah komponen FastICA setelah SMOTE
RANDOM_STATE      = 42
N_JOBS            = -1     # pakai semua CPU

# ─── Helper: train/test split berdasarkan patient_id ─────────

def split_by_patient(df: pd.DataFrame, split_info: dict):
    """
    Pisahkan DataFrame berdasarkan patient_id yang sudah ditentukan
    di split_info (dari Script 1).
    """
    train_patients = set(split_info['train_patients'])
    test_patients  = set(split_info['test_patients'])

    train_mask = df['patient_id'].isin(train_patients)
    test_mask  = df['patient_id'].isin(test_patients)

    return df[train_mask].copy(), df[test_mask].copy()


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

    # ── 0. Train / Test split ────────────────────────────────
    df_train, df_test = split_by_patient(df, split)
    print(f'\n  Train: {len(df_train)} sampel | '
          f'label dist: {df_train["label"].value_counts().to_dict()}')
    print(f'  Test : {len(df_test)} sampel | '
          f'label dist: {df_test["label"].value_counts().to_dict()}')

    X_train_raw = df_train[feat_cols].values.astype(np.float32)
    y_train     = df_train['label'].values

    X_test_raw  = df_test[feat_cols].values.astype(np.float32)
    y_test      = df_test['label'].values

    # Ganti NaN/Inf dengan 0
    X_train_raw = np.nan_to_num(X_train_raw, nan=0.0, posinf=0.0, neginf=0.0)
    X_test_raw  = np.nan_to_num(X_test_raw,  nan=0.0, posinf=0.0, neginf=0.0)

    # ── 1. StandardScaler (sebelum RFE) ──────────────────────
    print('\n  [1] StandardScaler...')
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train_raw)
    X_test_sc  = scaler.transform(X_test_raw)

    # ── 2. RFE (Wrapper Feature Selection) ───────────────────
    n_select = min(N_FEATURES_SELECT, len(feat_cols))
    print(f'\n  [2] RFE — menyeleksi {n_select} dari {len(feat_cols)} fitur...')
    print('      (Menggunakan RandomForest estimator, bisa beberapa menit...)')

    rf_estimator = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        n_jobs=N_JOBS,
        random_state=RANDOM_STATE,
    )
    rfe = RFE(
        estimator=rf_estimator,
        n_features_to_select=n_select,
        step=20,          # hapus 20 fitur per iterasi → lebih cepat
        verbose=1,
    )
    rfe.fit(X_train_sc, y_train)

    X_train_rfe = rfe.transform(X_train_sc)
    X_test_rfe  = rfe.transform(X_test_sc)

    selected_cols = [feat_cols[i] for i, s in enumerate(rfe.support_) if s]
    print(f'      Fitur terpilih: {len(selected_cols)}')

    # Simpan daftar fitur terpilih
    sel_path = OUTPUT_DIR / 'selected_features.txt'
    with open(sel_path, 'w') as f:
        f.write('\n'.join(selected_cols))
    print(f'      Disimpan: {sel_path}')

    # ── 3. SMOTE — hanya pada data TRAIN ─────────────────────
    print(f'\n  [3] SMOTE — menyeimbangkan data latih...')
    print(f'      Sebelum: {dict(zip(*np.unique(y_train, return_counts=True)))}')

    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_sm, y_train_sm = smote.fit_resample(X_train_rfe, y_train)

    print(f'      Setelah SMOTE: '
          f'{dict(zip(*np.unique(y_train_sm, return_counts=True)))}')
    print(f'      Shape X_train_sm: {X_train_sm.shape}')

    # ── 4. FastICA — reduksi dimensi ─────────────────────────
    n_ica = min(N_ICA_COMPONENTS, X_train_sm.shape[1], X_train_sm.shape[0] - 1)
    print(f'\n  [4] FastICA — reduksi ke {n_ica} komponen...')

    ica = FastICA(
        n_components=n_ica,
        random_state=RANDOM_STATE,
        max_iter=500,
        tol=0.01,
    )
    X_train_ica = ica.fit_transform(X_train_sm)
    X_test_ica  = ica.transform(X_test_rfe)

    print(f'      X_train_ica: {X_train_ica.shape}')
    print(f'      X_test_ica : {X_test_ica.shape}')

    # ── Simpan ────────────────────────────────────────────────
    out_pkl = OUTPUT_DIR / 'features_processed.pkl'
    with open(out_pkl, 'wb') as f:
        pickle.dump({
            # Data siap training
            'X_train': X_train_ica,
            'y_train': y_train_sm,
            'X_test':  X_test_ica,
            'y_test':  y_test,

            # Data intermediate (setelah RFE, sebelum SMOTE) — untuk referensi
            'X_train_rfe':    X_train_rfe,
            'y_train_orig':   y_train,
            'X_test_rfe':     X_test_rfe,

            # Transformer objects (untuk inference baru)
            'scaler':         scaler,
            'rfe':            rfe,
            'smote':          smote,
            'ica':            ica,
            'selected_cols':  selected_cols,
            'feat_cols':      feat_cols,

            # Metadata pasien
            'train_patients': split['train_patients'],
            'test_patients':  split['test_patients'],
            'df_train_meta':  df_train[['patient_id', 'session_id',
                                        'seg_global', 'label']].reset_index(drop=True),
            'df_test_meta':   df_test[['patient_id', 'session_id',
                                       'seg_global', 'label']].reset_index(drop=True),
        }, f)

    print(f'\n  Disimpan: {out_pkl}')
    print(f'\n  RINGKASAN:')
    print(f'    Fitur awal          : {len(feat_cols)}')
    print(f'    Fitur setelah RFE   : {len(selected_cols)}')
    print(f'    Sampel train (raw)  : {len(y_train)}')
    print(f'    Sampel train (SMOTE): {len(y_train_sm)}')
    print(f'    Komponen FastICA    : {n_ica}')
    print(f'    X_train final       : {X_train_ica.shape}')
    print(f'    X_test  final       : {X_test_ica.shape}')
    print('=' * 60)


if __name__ == '__main__':
    main()