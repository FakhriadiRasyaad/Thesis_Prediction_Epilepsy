#!/usr/bin/env python3
"""
Script 3 — Ekstraksi Fitur Multidomain
=======================================
Input  : pipeline_output/segments.pkl  (dari Script 2)
Output : pipeline_output/features.pkl
         pipeline_output/features.csv

Fitur per kanal (20 kanal × 15 fitur = 300 fitur total per segmen):
  Statistik Dasar  (5): Mean, Std, Skewness, Kurtosis, Energy
  Hjorth           (3): Activity, Mobility, Complexity
  Band Power Welch (5): Delta, Theta, Alpha, Beta, Gamma
  ─────────────────
  Total per kanal  : 13 fitur
  Total per segmen : 20 × 13 = 260 fitur
  (+ metadata: patient_id, session_id, label, is_epilepsy)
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

SFREQ = 256   # Hz

BANDS = {
    'delta': (0.5, 4.0),
    'theta': (4.0, 8.0),
    'alpha': (8.0, 13.0),
    'beta':  (13.0, 30.0),
    'gamma': (30.0, 45.0),
}

CHANNELS_TARGET = [
    'P4-O2', 'P3-O1', 'F4-C4', 'FP1-F3', 'T4-T6',
    'CZ-C4', 'F8-T4', 'C3-CZ', 'FP2-F4', 'C4-P4',
    'T6-O2', 'T3-C3', 'C3-P3', 'F3-C3', 'C4-T4',
    'T5-O1', 'FP2-F8', 'T3-T5', 'F7-T3', 'FP1-F7',
]

# ─── Fitur per kanal ─────────────────────────────────────────

def feat_statistical(sig: np.ndarray) -> dict:
    """Mean, Std, Skewness, Kurtosis, Energy."""
    return {
        'mean':     float(np.mean(sig)),
        'std':      float(np.std(sig, ddof=1)),
        'skewness': float(skew(sig)),
        'kurtosis': float(kurtosis(sig)),
        'energy':   float(np.sum(sig ** 2)),
    }


def feat_hjorth(sig: np.ndarray) -> dict:
    """
    Parameter Hjorth:
      Activity   = var(sig)
      Mobility   = std(diff(sig)) / std(sig)
      Complexity = mobility(diff(sig)) / mobility(sig)
    """
    d1 = np.diff(sig)
    d2 = np.diff(d1)

    var_x  = np.var(sig, ddof=1) + 1e-12
    var_d1 = np.var(d1, ddof=1) + 1e-12
    var_d2 = np.var(d2, ddof=1) + 1e-12

    activity   = float(var_x)
    mobility   = float(np.sqrt(var_d1 / var_x))
    complexity = float(np.sqrt(var_d2 / var_d1) / mobility) if mobility > 0 else 0.0

    return {
        'hjorth_activity':   activity,
        'hjorth_mobility':   mobility,
        'hjorth_complexity': complexity,
    }


def feat_bandpower(sig: np.ndarray, sfreq: int = SFREQ,
                   bands: dict = BANDS) -> dict:
    """
    Band power menggunakan metode Welch.
    Kembalikan dict {band_name: power_dB}.
    """
    nperseg = min(len(sig), sfreq * 2)   # 2-detik window
    ff, pp  = welch(sig, fs=sfreq, nperseg=nperseg)

    result = {}
    for bname, (fl, fh) in bands.items():
        mask = (ff >= fl) & (ff <= fh)
        power = float(np.mean(pp[mask])) if mask.any() else 0.0
        result[f'bp_{bname}'] = float(10 * np.log10(power + 1e-12))
    return result


def extract_features_segment(seg: np.ndarray, ch_names: list) -> dict:
    """
    Ekstraksi semua fitur untuk satu segmen.
    seg shape: (n_ch, n_samples)
    Kembalikan flat dict.
    """
    feat = {}
    for i, ch in enumerate(ch_names):
        sig = seg[i].astype(np.float64)
        ch_key = ch.replace('-', '_').replace(' ', '')

        stat = feat_statistical(sig)
        hj   = feat_hjorth(sig)
        bp   = feat_bandpower(sig)

        for k, v in {**stat, **hj, **bp}.items():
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

    print(f'  Total segmen : {N}')
    print(f'  Jumlah kanal : {n_ch}')
    print(f'  Samples/seg  : {n_samp}')
    print(f'  Fitur/kanal  : 13 (5 stat + 3 hjorth + 5 bp)')
    print(f'  Fitur total  : {n_ch * 13}')
    print()

    records = []
    for i in range(N):
        if i % 500 == 0:
            print(f'  [{i}/{N}] extracting...')

        seg   = seg_data[i]
        meta  = seg_meta[i]
        feats = extract_features_segment(seg, ch_names)

        # Tambahkan metadata
        feats['patient_id']  = meta['patient_id']
        feats['session_id']  = meta['session_id']
        feats['seg_global']  = meta['seg_global']
        feats['window_no']   = meta['window_no']
        feats['start_time']  = meta['start_time']
        feats['label']       = meta['label']
        feats['is_epilepsy'] = meta['is_epilepsy']

        records.append(feats)

    df = pd.DataFrame(records)

    # Kolom fitur (tanpa metadata)
    meta_cols = ['patient_id', 'session_id', 'seg_global',
                 'window_no', 'start_time', 'label', 'is_epilepsy']
    feat_cols = [c for c in df.columns if c not in meta_cols]

    print(f'\n  Shape DataFrame: {df.shape}')
    print(f'  Fitur columns  : {len(feat_cols)}')
    print(f'  Label dist     : {df["label"].value_counts().to_dict()}')

    # Simpan
    feat_pkl = OUTPUT_DIR / 'features.pkl'
    with open(feat_pkl, 'wb') as f:
        pickle.dump({
            'df':        df,
            'feat_cols': feat_cols,
            'meta_cols': meta_cols,
            'split':     split,
        }, f)
    print(f'\n  Features disimpan: {feat_pkl}')

    csv_path = OUTPUT_DIR / 'features.csv'
    df.to_csv(csv_path, index=False)
    print(f'  CSV disimpan      : {csv_path}')
    print('=' * 60)


if __name__ == '__main__':
    main()