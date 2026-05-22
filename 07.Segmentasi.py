#!/usr/bin/env python3
"""
Script 2 — Segmentasi & Pelabelan Temporal (SOP-SPH)
=====================================================
Input  : pipeline_output/preprocessed_data.pkl  (dari Script 1)
         pipeline_output/split_info.json
         pipeline_output/labels/  (CSV label per sesi)

Logika segmentasi:
  - Window non-overlap 5 detik = 1280 sampel @ 256 Hz
  - Dari setiap window 5 menit (60 segmen):
      Pasien Non-Epilepsi:
        * Segmen 0–35  (3 menit) → label 0 (interictal)
        * Segmen 36–59 (2 menit) → label 1 (preictal/SPH)
      Pasien Epilepsi (ada seizure):
        * Seluruh 60 segmen      → label 1 (SOP)
  - Setiap segmen juga diberi patient_id untuk GroupShuffleSplit

Output : pipeline_output/segments.pkl
         pipeline_output/segments_meta.csv
"""

import pickle
import json
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path

import numpy as np
import pandas as pd

# ─── Konfigurasi ─────────────────────────────────────────────
BASE_DIR   = Path(r'D:\TUSZ_OUTPUT\Pemisah_EDF')
OUTPUT_DIR = BASE_DIR / 'pipeline_output'
LABEL_DIR  = OUTPUT_DIR / 'labels'

SFREQ        = 256          # Hz setelah resample
SEG_SAMPLES  = 1280         # 5 detik × 256 Hz
WIN_DURATION = 300          # 5 menit dalam detik
WIN_SEGMENTS = 60           # segmen per window (300s / 5s)
SPH_SEGMENTS = 36           # 3 menit = 36 segmen interictal (non-epilepsi)
SOP_SEGMENTS = 24           # 2 menit = 24 segmen preictal  (non-epilepsi)


# ─── Load preprocessed data ──────────────────────────────────

def load_preprocessed(pkl_path: Path):
    with open(pkl_path, 'rb') as f:
        bundle = pickle.load(f)
    return bundle['data'], bundle['meta'], bundle['split']


# ─── Tentukan status epilepsi pasien ─────────────────────────

def is_epilepsy_patient(patient_id: str, label_dir: Path) -> bool:
    """
    Cek apakah pasien punya minimal satu event 'ictal' di label CSV.
    Jika label CSV tidak ada, asumsi Non-Epilepsi.
    """
    pattern = f'*{patient_id}*_labels.csv'
    files = list(label_dir.glob(pattern))
    for f in files:
        df = pd.read_csv(f)
        if 'label' in df.columns and (df['label'] == 'ictal').any():
            return True
    return False


# ─── Segmentasi satu rekaman ─────────────────────────────────

def segment_recording(
    data: np.ndarray,      # shape (n_ch, n_samples)
    patient_id: str,
    session_id: str,
    is_epilepsy: bool,
    sfreq: int = SFREQ,
) -> list[dict]:
    """
    Potong data menjadi segmen non-overlap 5 detik.
    Kembalikan list of dict per segmen.
    """
    n_ch, n_samples = data.shape
    segments = []

    # Total segmen yang tersedia
    n_total_segs = n_samples // SEG_SAMPLES

    # Iterasi per window 5 menit
    seg_idx = 0
    while seg_idx + WIN_SEGMENTS <= n_total_segs:
        for local_i in range(WIN_SEGMENTS):
            global_i = seg_idx + local_i
            start    = global_i * SEG_SAMPLES
            end      = start + SEG_SAMPLES
            seg_data = data[:, start:end]

            # ── Pelabelan ───────────────────────────────────
            if is_epilepsy:
                label = 1   # seluruh 5 menit = SOP (Seizure Occurrence Period)
            else:
                # 3 menit pertama = interictal (0), 2 menit terakhir = preictal (1)
                label = 0 if local_i < SPH_SEGMENTS else 1

            segments.append({
                'patient_id':  patient_id,
                'session_id':  session_id,
                'seg_global':  global_i,
                'seg_local':   local_i,
                'window_no':   seg_idx // WIN_SEGMENTS,
                'start_sample': start,
                'end_sample':  end,
                'start_time':  start / sfreq,
                'end_time':    end   / sfreq,
                'label':       label,
                'is_epilepsy': int(is_epilepsy),
                'data':        seg_data,   # (n_ch, 1280)
            })

        seg_idx += WIN_SEGMENTS

    # Sisa segmen di luar kelipatan 5 menit (jika ada) — label sesuai konteks
    remaining = n_total_segs - seg_idx
    for local_i in range(remaining):
        global_i = seg_idx + local_i
        start    = global_i * SEG_SAMPLES
        end      = start + SEG_SAMPLES
        seg_data = data[:, start:end]
        label    = 1 if is_epilepsy else 0   # sisa diasumsikan interictal / SOP
        segments.append({
            'patient_id':   patient_id,
            'session_id':   session_id,
            'seg_global':   global_i,
            'seg_local':    local_i,
            'window_no':    seg_idx // WIN_SEGMENTS,
            'start_sample': start,
            'end_sample':   end,
            'start_time':   start / sfreq,
            'end_time':     end   / sfreq,
            'label':        label,
            'is_epilepsy':  int(is_epilepsy),
            'data':         seg_data,
        })

    return segments


# ─── Main ────────────────────────────────────────────────────

def main():
    print('=' * 60)
    print('  Script 2 — Segmentasi & Pelabelan (SOP-SPH)')
    print('=' * 60)

    pkl_path = OUTPUT_DIR / 'preprocessed_data.pkl'
    if not pkl_path.exists():
        print(f'  ERROR: {pkl_path} tidak ditemukan.')
        print('  Jalankan Script 1 terlebih dahulu.')
        return

    raw_data, meta, split_info = load_preprocessed(pkl_path)

    all_segments = []
    summary = []

    for (patient_id, session_id), data in sorted(raw_data.items()):
        is_epi = is_epilepsy_patient(patient_id, LABEL_DIR)
        segs   = segment_recording(data, patient_id, session_id, is_epi)
        all_segments.extend(segs)

        n0 = sum(1 for s in segs if s['label'] == 0)
        n1 = sum(1 for s in segs if s['label'] == 1)
        print(f'  {patient_id}/{session_id} | epilepsy={is_epi} | '
              f'{len(segs)} segs | label0={n0} | label1={n1}')
        summary.append({
            'patient_id':  patient_id,
            'session_id':  session_id,
            'is_epilepsy': is_epi,
            'n_segments':  len(segs),
            'n_label0':    n0,
            'n_label1':    n1,
        })

    print(f'\n  Total segmen: {len(all_segments)}')
    print(f'  Label 0 (interictal): '
          f'{sum(1 for s in all_segments if s["label"] == 0)}')
    print(f'  Label 1 (preictal/SOP): '
          f'{sum(1 for s in all_segments if s["label"] == 1)}')

    # ── Tentukan canonical shape ─────────────────────────────
    # Shape bisa bervariasi karena jumlah channel berbeda antar sesi
    # atau segmen sisa yang sample-nya kurang dari SEG_SAMPLES.
    # Gunakan shape terbanyak sebagai canonical, pad/truncate sisanya.

    all_shapes = [s['data'].shape for s in all_segments]
    # canonical n_ch: ambil modus (shape terbanyak)
    from collections import Counter
    shape_counter = Counter(all_shapes)
    canonical_shape = shape_counter.most_common(1)[0][0]   # (n_ch, n_samp)
    n_ch_canon, n_samp_canon = canonical_shape

    print(f'\n  Canonical shape : ({n_ch_canon}, {n_samp_canon})')
    shape_varied = [(i, s) for i, s in enumerate(all_shapes) if s != canonical_shape]
    if shape_varied:
        print(f'  Segmen dengan shape berbeda: {len(shape_varied)} '
              f'(akan di-pad/truncate)')

    def to_canonical(arr: np.ndarray, n_ch: int, n_samp: int) -> np.ndarray:
        """Pad atau truncate arr ke shape (n_ch, n_samp)."""
        out = np.zeros((n_ch, n_samp), dtype=arr.dtype)
        ch_take   = min(arr.shape[0], n_ch)
        samp_take = min(arr.shape[1], n_samp)
        out[:ch_take, :samp_take] = arr[:ch_take, :samp_take]
        return out

    seg_data_only = [
        to_canonical(s['data'], n_ch_canon, n_samp_canon)
        for s in all_segments
    ]
    seg_meta_only = [
        {k: v for k, v in s.items() if k != 'data'}
        for s in all_segments
    ]

    stacked = np.stack(seg_data_only)   # (N, n_ch, n_samp)
    print(f'  Stack shape     : {stacked.shape}')

    # Simpan
    seg_pkl = OUTPUT_DIR / 'segments.pkl'
    with open(seg_pkl, 'wb') as f:
        pickle.dump({
            'data':           stacked,
            'meta':           seg_meta_only,
            'split':          split_info,
            'canonical_shape': canonical_shape,
        }, f)
    print(f'\n  Segmen disimpan: {seg_pkl}')

    # Summary CSV
    df_summary = pd.DataFrame(summary)
    csv_path   = OUTPUT_DIR / 'segments_meta.csv'
    df_summary.to_csv(csv_path, index=False)
    print(f'  Meta disimpan  : {csv_path}')
    print('=' * 60)


if __name__ == '__main__':
    main()