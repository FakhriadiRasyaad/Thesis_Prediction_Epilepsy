#!/usr/bin/env python3
"""
Script 3 — Ekstraksi Fitur Multidomain
=======================================
Input  : pipeline_output/segments.pkl  (dari Script 2 — ictal-first backward)
Output : pipeline_output/features.pkl
         pipeline_output/features.csv

Fitur per kanal (20 kanal):
  ─────────────────────────────────────────────
  Statistik Dasar  (5) : Mean, Std, Skewness, Kurtosis, Energy
  Hjorth           (3) : Activity, Mobility, Complexity
  Band Power Welch (5) : Delta(0.5–4), Theta(4–8), Alpha(8–13),
                         Beta(13–30), Gamma(30–45)
  ─────────────────────────────────────────────
  Total per kanal      : 13 fitur
  Total per segmen     : 20 × 13 = 260 fitur

Catatan:
  - Label 0 = interictal  (30% jauh dari onset)
  - Label 1 = preictal    (70% dekat onset)
  - Segmen ictal sudah di-skip di Script 2
"""

import pickle
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import skew, kurtosis

# ─── Konfigurasi ─────────────────────────────────────────────
BASE_DIR   = Path(r'D:\TUSZ_OUTPUT\Pemisah_EDF')
OUTPUT_DIR = BASE_DIR / 'pipeline_output'

SFREQ = 256

BANDS = {
    'delta': (0.5,  4.0),
    'theta': (4.0,  8.0),
    'alpha': (8.0, 13.0),
    'beta':  (13.0, 30.0),
    'gamma': (30.0, 45.0),
}

CHANNELS_TARGET = [
    'P4-O2',  'P3-O1',  'F4-C4',  'FP1-F3', 'T4-T6',
    'CZ-C4',  'F8-T4',  'C3-CZ',  'FP2-F4', 'C4-P4',
    'T6-O2',  'T3-C3',  'C3-P3',  'F3-C3',  'C4-T4',
    'T5-O1',  'FP2-F8', 'T3-T5',  'F7-T3',  'FP1-F7',
]


# ─── Fungsi fitur per kanal ──────────────────────────────────

def feat_statistical(sig: np.ndarray) -> dict:
    return {
        'mean':     float(np.mean(sig)),
        'std':      float(np.std(sig, ddof=1)),
        'skewness': float(skew(sig)),
        'kurtosis': float(kurtosis(sig)),
        'energy':   float(np.sum(sig ** 2)),
    }


def feat_hjorth(sig: np.ndarray) -> dict:
    d1 = np.diff(sig)
    d2 = np.diff(d1)
    var_x  = np.var(sig, ddof=1) + 1e-12
    var_d1 = np.var(d1,  ddof=1) + 1e-12
    var_d2 = np.var(d2,  ddof=1) + 1e-12
    mobility   = float(np.sqrt(var_d1 / var_x))
    complexity = float(np.sqrt(var_d2 / var_d1) / (mobility + 1e-12))
    return {
        'hjorth_activity':   float(var_x),
        'hjorth_mobility':   mobility,
        'hjorth_complexity': complexity,
    }


def feat_bandpower(sig: np.ndarray, sfreq: int = SFREQ) -> dict:
    nperseg = min(len(sig), sfreq * 2)
    ff, pp  = welch(sig, fs=sfreq, nperseg=nperseg)
    result  = {}
    for bname, (fl, fh) in BANDS.items():
        mask  = (ff >= fl) & (ff <= fh)
        power = float(np.mean(pp[mask])) if mask.any() else 0.0
        result[f'bp_{bname}'] = float(10 * np.log10(power + 1e-12))
    return result


def extract_segment_features(seg: np.ndarray, ch_names: list) -> dict:
    """
    seg shape: (n_ch, n_samples)
    Kembalikan flat dict semua fitur.
    """
    feat = {}
    for i, ch in enumerate(ch_names):
        sig    = seg[i].astype(np.float64)
        ch_key = ch.replace('-', '_').replace(' ', '')
        for k, v in {**feat_statistical(sig),
                     **feat_hjorth(sig),
                     **feat_bandpower(sig)}.items():
            feat[f'{ch_key}__{k}'] = v
    return feat


# ─── Main ────────────────────────────────────────────────────

def main():
    print('=' * 60)
    print('  Script 3 — Ekstraksi Fitur Multidomain')
    print('=' * 60)

    seg_pkl = OUTPUT_DIR / 'segments.pkl'
    if not seg_pkl.exists():
        print(f'  ERROR: {seg_pkl} tidak ditemukan.')
        print('  Jalankan Script 2 terlebih dahulu.')
        return

    with open(seg_pkl, 'rb') as f:
        bundle = pickle.load(f)

    seg_data = bundle['data']    # (N, n_ch, 1280)
    seg_meta = bundle['meta']    # list of dict
    split    = bundle['split']

    N, n_ch, n_samp = seg_data.shape
    ch_names = CHANNELS_TARGET[:n_ch]

    print(f'  Total segmen  : {N}')
    print(f'  Kanal         : {n_ch}')
    print(f'  Samples/seg   : {n_samp}')
    print(f'  Fitur/kanal   : 13  (5 stat + 3 hjorth + 5 bp)')
    print(f'  Fitur total   : {n_ch * 13}')

    # ── Distribusi label ─────────────────────────────────────
    labels = [m['label'] for m in seg_meta]
    n0 = labels.count(0)
    n1 = labels.count(1)
    print(f'  Label 0 (inter)   : {n0}  ({100*n0/N:.1f}%)')
    print(f'  Label 1 (preictal): {n1}  ({100*n1/N:.1f}%)')
    print()

    records = []
    for i in range(N):
        if i % 1000 == 0:
            print(f'  [{i:>6}/{N}] extracting...')

        feats = extract_segment_features(seg_data[i], ch_names)
        m     = seg_meta[i]

        # Tambahkan metadata
        feats['patient_id']  = m['patient_id']
        feats['session_id']  = m['session_id']
        feats['seg_global']  = m['seg_global']
        feats['start_time']  = m['start_time']
        feats['onset_s']     = m.get('onset_s', 0.0)
        feats['has_ictal']   = m.get('has_ictal', 0)
        feats['label']       = m['label']

        records.append(feats)

    df = pd.DataFrame(records)

    meta_cols = ['patient_id', 'session_id', 'seg_global',
                 'start_time', 'onset_s', 'has_ictal', 'label']
    feat_cols = [c for c in df.columns if c not in meta_cols]

    # Ganti NaN/Inf
    df[feat_cols] = df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    print(f'\n  DataFrame shape : {df.shape}')
    print(f'  Fitur columns   : {len(feat_cols)}')
    print(f'  Label dist      : {df["label"].value_counts().to_dict()}')

    # ── Simpan ───────────────────────────────────────────────
    feat_pkl = OUTPUT_DIR / 'features.pkl'
    with open(feat_pkl, 'wb') as f:
        pickle.dump({
            'df':        df,
            'feat_cols': feat_cols,
            'meta_cols': meta_cols,
            'split':     split,
        }, f)
    print(f'\n  Features disimpan : {feat_pkl}')

    csv_path = OUTPUT_DIR / 'features.csv'
    df.to_csv(csv_path, index=False)
    print(f'  CSV disimpan      : {csv_path}')
    print('=' * 60)


if __name__ == '__main__':
    main()