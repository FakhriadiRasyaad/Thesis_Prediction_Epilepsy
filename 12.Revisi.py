#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script 12 — Uji Kombinasi Grup Fitur (16 Kanal)
================================================
Input  : pipeline_output/features.csv   (output Script 08 — 260 fitur = 20 kanal x 13)
Output : pipeline_output/ablation_results.csv   (semua skor, baris = eksperimen x model)
         pipeline_output/ablation_pivot.csv      (ringkasan ROC-AUC: baris=eksperimen, kolom=model)
         (opsional) pipeline_output/ablation_chart.png

Model yang diuji (4): KNN k=5, Naive Bayes, SVM RBF, Decision Tree

Eksperimen (7 kombinasi unik + 1 uji random):
  1 all              = stat + hjorth + bandpower      (= #8, identik)
  2 stat
  3 bandpower
  4 hjorth
  5 stat+hjorth
  6 stat+bandpower
  7 hjorth+bandpower
  9 uji data random  (sanity check: model dites pakai data acak)

Pipeline tiap eksperimen:
  pilih kolom (16 kanal & grup terpilih) -> StandardScaler -> SMOTE(train) -> latih 4 model -> evaluasi
  Split train/test PER PASIEN (anti-bocor), DIKUNCI sama untuk semua eksperimen.
  Metrik: Accuracy, Sensitivity (TPR), Specificity (TNR), F1-macro, ROC-AUC.
"""

import warnings, time
warnings.filterwarnings('ignore')
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             f1_score, roc_auc_score)
from imblearn.over_sampling import SMOTE

# ════════════════════════════════════════════════════════════════
#  KONFIGURASI  — sesuaikan path bila perlu
# ════════════════════════════════════════════════════════════════
BASE_DIR   = Path(r'D:\TUSZ_OUTPUT\Pemisah_EDF')
OUTPUT_DIR = BASE_DIR / 'pipeline_output'
FEATURES_CSV = OUTPUT_DIR / 'features.csv'      # ganti bila lokasinya beda

RANDOM_STATE = 42
TEST_SIZE    = 0.30        # proporsi PASIEN untuk test
MAKE_CHART   = True        # set False bila tidak mau plot

# Cap baris latih setelah SMOTE (None = pakai semua).
# Set angka mis. 6000 bila SVM RBF terlalu lambat di PC Anda.
N_CAP = None

META_COLS = ['patient_id', 'session_id', 'seg_global',
             'start_time', 'onset_s', 'has_ictal', 'label']

# 13 suffix fitur per kanal, dikelompokkan 3 grup
STAT   = ['mean', 'std', 'skewness', 'kurtosis', 'energy']          # 5
HJORTH = ['hjorth_activity', 'hjorth_mobility', 'hjorth_complexity']  # 3
BP     = ['bp_delta', 'bp_theta', 'bp_alpha', 'bp_beta', 'bp_gamma']  # 5
GROUPS = {'stat': STAT, 'hjorth': HJORTH, 'bp': BP}

# 16 kanal = kanal ke-1..16 (urutan montage). Ubah daftar ini bila perlu.
CHANNELS_16 = [
    'P4_O2', 'P3_O1', 'F4_C4', 'FP1_F3', 'T4_T6', 'CZ_C4', 'F8_T4', 'C3_CZ',
    'FP2_F4', 'C4_P4', 'T6_O2', 'T3_C3', 'C3_P3', 'F3_C3', 'C4_T4', 'T5_O1',
]

# 7 kombinasi unik (catatan: #8 = stat+hjorth+bp = #1 'all', identik → tidak diulang)
EXPERIMENTS = {
    '1_all'          : ['stat', 'hjorth', 'bp'],
    '2_stat'         : ['stat'],
    '3_bandpower'    : ['bp'],
    '4_hjorth'       : ['hjorth'],
    '5_stat+hjorth'  : ['stat', 'hjorth'],
    '6_stat+bp'      : ['stat', 'bp'],
    '7_hjorth+bp'    : ['hjorth', 'bp'],
}


# ─── Model ──────────────────────────────────────────────────────
def get_models():
    return {
        'KNN k5':        KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        'Naive Bayes':   GaussianNB(),
        'SVM RBF':       SVC(kernel='rbf', C=1.0, gamma='scale',
                             probability=True, random_state=RANDOM_STATE),
        'Decision Tree': DecisionTreeClassifier(max_depth=10,
                                                random_state=RANDOM_STATE),
    }


# ─── Metrik ─────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred, y_prob=None):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    auc = float('nan')
    if y_prob is not None and len(np.unique(y_true)) > 1:
        try:
            auc = roc_auc_score(y_true, y_prob)
        except Exception:
            pass
    return {
        'accuracy':    round(accuracy_score(y_true, y_pred), 4),
        'sensitivity': round(tp / (tp + fn + 1e-9), 4),   # TPR — preictal
        'specificity': round(tn / (tn + fp + 1e-9), 4),   # TNR — interictal
        'f1_macro':    round(f1_score(y_true, y_pred, average='macro',
                                      zero_division=0), 4),
        'roc_auc':     round(auc, 4),
        'TP': int(tp), 'TN': int(tn), 'FP': int(fp), 'FN': int(fn),
    }


# ─── Pilih kolom sesuai kanal + grup ────────────────────────────
def cols_for(feat_cols, chans, groups):
    suff = set(sum([GROUPS[g] for g in groups], []))
    keep = []
    for c in feat_cols:
        ch, s = c.split('__')
        if ch in chans and s in suff:
            keep.append(c)
    return keep


# ─── Latih & evaluasi 4 model untuk satu set fitur ──────────────
def run_models(X_tr, y_tr, X_te, y_te):
    rows, fitted = [], {}
    for name, mdl in get_models().items():
        t = time.time()
        mdl.fit(X_tr, y_tr)
        y_pred = mdl.predict(X_te)
        y_prob = mdl.predict_proba(X_te)[:, 1] if hasattr(mdl, 'predict_proba') else None
        m = compute_metrics(y_te, y_pred, y_prob)
        m['model'] = name
        m['sec']   = round(time.time() - t, 1)
        rows.append(m)
        fitted[name] = mdl
        print(f'     {name:15s} acc={m["accuracy"]:.3f}  '
              f'sens={m["sensitivity"]:.3f}  spec={m["specificity"]:.3f}  '
              f'f1={m["f1_macro"]:.3f}  auc={m["roc_auc"]:.3f}  ({m["sec"]}s)')
    return rows, fitted


# ════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════
def main():
    print('=' * 70)
    print('  Script 12 — Ablation Grup Fitur (16 Kanal) — 4 Model')
    print('=' * 70)

    if not FEATURES_CSV.exists():
        print(f'  ERROR: {FEATURES_CSV} tidak ditemukan.')
        return

    df = pd.read_csv(FEATURES_CSV)
    feat_cols = [c for c in df.columns if c not in META_COLS]
    print(f'  Total segmen : {len(df)}')
    print(f'  Total fitur  : {len(feat_cols)}')
    print(f'  Pasien       : {df["patient_id"].nunique()}')
    print(f'  Label        : {df["label"].value_counts().to_dict()}')
    print(f'  Kanal dipakai: 16 → {CHANNELS_16}')

    # ── Split per pasien (DIKUNCI, sama utk semua eksperimen) ────
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE,
                            random_state=RANDOM_STATE)
    tr_idx, te_idx = next(gss.split(df, df['label'], groups=df['patient_id']))
    df_tr, df_te = df.iloc[tr_idx], df.iloc[te_idx]
    print(f'\n  Train: {len(df_tr)} seg / {df_tr["patient_id"].nunique()} pasien '
          f'{df_tr["label"].value_counts().to_dict()}')
    print(f'  Test : {len(df_te)} seg / {df_te["patient_id"].nunique()} pasien '
          f'{df_te["label"].value_counts().to_dict()}')

    y_tr_full = df_tr['label'].values
    y_te      = df_te['label'].values

    all_rows = []
    store_all = None    # simpan pipeline eksperimen 'all' untuk uji random

    for exp, groups in EXPERIMENTS.items():
        cols = cols_for(feat_cols, CHANNELS_16, groups)
        X_tr = np.nan_to_num(df_tr[cols].values.astype(np.float32))
        X_te = np.nan_to_num(df_te[cols].values.astype(np.float32))

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_tr)
        X_te = scaler.transform(X_te)

        X_tr_sm, y_tr_sm = SMOTE(random_state=RANDOM_STATE).fit_resample(X_tr, y_tr_full)
        if N_CAP and len(X_tr_sm) > N_CAP:
            from sklearn.model_selection import train_test_split as _tts
            X_tr_sm, _, y_tr_sm, _ = _tts(X_tr_sm, y_tr_sm, train_size=N_CAP,
                                          stratify=y_tr_sm, random_state=RANDOM_STATE)

        print(f'\n── {exp}  | {len(cols)} fitur (16 kanal x {len(cols)//16}) '
              f'| train(SMOTE)={X_tr_sm.shape[0]} | test={len(y_te)}')
        rows, fitted = run_models(X_tr_sm, y_tr_sm, X_te, y_te)
        for r in rows:
            r['experiment'] = exp
            r['n_features'] = len(cols)
        all_rows += rows

        if exp == '1_all':
            store_all = dict(scaler=scaler, fitted=fitted, cols=cols,
                             X_te=X_te, y_te=y_te)

    # ════════════════════════════════════════════════════════════
    #  EKSPERIMEN 9 — UJI DATA RANDOM (sanity check)
    # ════════════════════════════════════════════════════════════
    print('\n' + '=' * 70)
    print('  EKSPERIMEN 9 — UJI DATA RANDOM (pakai model dari eksperimen "all")')
    print('=' * 70)
    print('  Tujuan: memastikan model belajar struktur asli, bukan kebetulan.')
    print('  (a) Data fitur ACAK ~N(0,1) → lihat sebaran prediksi model.')
    print('  (b) Label test DIACAK → metrik harus jatuh ke ~kebetulan (AUC~0.5).')

    rng = np.random.default_rng(RANDOM_STATE)
    X_rand = rng.standard_normal(store_all['X_te'].shape).astype(np.float32)
    y_te2  = store_all['y_te']
    y_shuffle = rng.permutation(y_te2)   # label diacak

    rand_rows = []
    for name, mdl in store_all['fitted'].items():
        # (a) prediksi pada data acak
        yp_rand = mdl.predict(X_rand)
        frac_pre = float(np.mean(yp_rand == 1))   # proporsi diprediksi preictal
        # (b) permutation test: label asli diacak vs prediksi pada test ASLI
        yp_real = mdl.predict(store_all['X_te'])
        yprob_real = (mdl.predict_proba(store_all['X_te'])[:, 1]
                      if hasattr(mdl, 'predict_proba') else None)
        m_perm = compute_metrics(y_shuffle, yp_real, yprob_real)
        print(f'\n  {name}:')
        print(f'     (a) data acak → prediksi preictal = {frac_pre*100:.1f}% '
              f'(idealnya tidak yakin / dekat proporsi kelas)')
        print(f'     (b) label diacak → acc={m_perm["accuracy"]:.3f}  '
              f'auc={m_perm["roc_auc"]:.3f}  (harus ~0.5 bila model valid)')
        rand_rows.append({
            'experiment': '9_random', 'model': name, 'n_features': len(store_all['cols']),
            'rand_pred_preictal_frac': round(frac_pre, 4),
            'perm_accuracy': m_perm['accuracy'],
            'perm_roc_auc':  m_perm['roc_auc'],
        })

    # ════════════════════════════════════════════════════════════
    #  SIMPAN HASIL
    # ════════════════════════════════════════════════════════════
    res = pd.DataFrame(all_rows)[
        ['experiment', 'model', 'n_features', 'accuracy', 'sensitivity',
         'specificity', 'f1_macro', 'roc_auc', 'TP', 'TN', 'FP', 'FN', 'sec']]
    res_path = OUTPUT_DIR / 'ablation_results.csv'
    res.to_csv(res_path, index=False)

    pd.DataFrame(rand_rows).to_csv(OUTPUT_DIR / 'ablation_random_test.csv', index=False)

    # Pivot ROC-AUC: baris=eksperimen, kolom=model
    pivot = res.pivot(index='experiment', columns='model', values='roc_auc')
    pivot.to_csv(OUTPUT_DIR / 'ablation_pivot.csv')

    print('\n' + '=' * 70)
    print('  RINGKASAN ROC-AUC (baris=eksperimen, kolom=model)')
    print('=' * 70)
    print(pivot.round(3).to_string())

    print('\n  Model terbaik per eksperimen (berdasar ROC-AUC):')
    for exp in EXPERIMENTS:
        sub = res[res['experiment'] == exp]
        best = sub.loc[sub['roc_auc'].idxmax()]
        print(f'    {exp:16s} → {best["model"]:14s} '
              f'auc={best["roc_auc"]:.3f}  acc={best["accuracy"]:.3f}')

    print(f'\n  Disimpan:')
    print(f'    {res_path}')
    print(f'    {OUTPUT_DIR / "ablation_pivot.csv"}')
    print(f'    {OUTPUT_DIR / "ablation_random_test.csv"}')

    # ── Chart opsional ───────────────────────────────────────────
    if MAKE_CHART:
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            models = list(get_models().keys())
            exps   = list(EXPERIMENTS.keys())
            x = np.arange(len(exps)); w = 0.2
            fig, ax = plt.subplots(figsize=(12, 5))
            for i, mdl in enumerate(models):
                vals = [pivot.loc[e, mdl] for e in exps]
                ax.bar(x + i*w, vals, w, label=mdl)
            ax.set_xticks(x + w*1.5)
            ax.set_xticklabels(exps, rotation=25, ha='right', fontsize=8)
            ax.set_ylabel('ROC-AUC'); ax.set_ylim(0, 1.0)
            ax.axhline(0.5, color='gray', ls='--', lw=0.8)
            ax.set_title('Perbandingan Grup Fitur (16 kanal) — ROC-AUC per Model',
                         fontweight='bold')
            ax.legend(fontsize=8); ax.spines[['top', 'right']].set_visible(False)
            fig.tight_layout()
            fig.savefig(OUTPUT_DIR / 'ablation_chart.png', dpi=130, bbox_inches='tight')
            print(f'    {OUTPUT_DIR / "ablation_chart.png"}')
        except Exception as e:
            print(f'  (chart dilewati: {e})')

    print('=' * 70)


if __name__ == '__main__':
    main()