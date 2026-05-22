#!/usr/bin/env python3
"""
Script 2 — Segmentasi & Pelabelan Temporal (Ictal-First Backward)
==================================================================
Input  : pipeline_output/preprocessed_data.pkl  (dari Script 1)
         pipeline_output/labels/  (CSV label per sesi)

Logika pelabelan (ictal-first backward):
  1. Cari posisi ictal dari label CSV.
  2. Ambil semua segmen NON-ICTAL sebelum onset ictal pertama
     sebagai "non-ictal pool".
  3. Dari non-ictal pool, hitung mundur dari onset:
       - 30% awal (jauh dari onset)  → label 0 (interictal)
       - 70% akhir (dekat onset)     → label 1 (preictal)
  4. Segmen ictal → di-SKIP (tidak dimasukkan ke dataset).

  Untuk pasien tanpa seizure (non-epilepsi):
       - Seluruh rekaman = non-ictal pool
       - 30% awal  → label 0 (interictal)
       - 70% akhir → label 1 (preictal simulasi)

Contoh:
  Rekaman 10 menit, ictal menit 6–10:
    non-ictal pool = menit 0–6 → 72 segmen
    30% awal  (22 seg, menit 0–~1.8)  → label 0 (interictal)
    70% akhir (50 seg, menit ~1.8–6)  → label 1 (preictal)
    menit 6–10 → di-skip

Output : pipeline_output/segments.pkl
         pipeline_output/segments_meta.csv
"""

import pickle
import warnings
warnings.filterwarnings('ignore')

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

# ─── Konfigurasi ─────────────────────────────────────────────
BASE_DIR   = Path(r'D:\TUSZ_OUTPUT\Pemisah_EDF')
OUTPUT_DIR = BASE_DIR / 'pipeline_output'
LABEL_DIR  = OUTPUT_DIR / 'labels'

SFREQ        = 256    # Hz setelah resample
SEG_SAMPLES  = 1280   # 5 detik × 256 Hz
RATIO_INTER  = 0.30   # 30% awal pool  → interictal (label 0)
RATIO_PREICT = 0.70   # 70% akhir pool → preictal   (label 1)


# ─── Load preprocessed data ──────────────────────────────────

def load_preprocessed(pkl_path: Path):
    with open(pkl_path, 'rb') as f:
        bundle = pickle.load(f)
    return bundle['data'], bundle['meta'], bundle['split']


# ─── Baca interval ictal dari label CSV ──────────────────────

def get_ictal_intervals(patient_id: str, session_id: str,
                        label_dir: Path) -> list:
    """
    Kembalikan list of (start_time, end_time) interval ictal (detik).
    Kosong jika tidak ada label CSV atau tidak ada baris ictal.
    """
    # Coba beberapa pola nama file
    patterns = [
        f'*{patient_id}*{session_id}*_labels.csv',
        f'*{patient_id}*{session_id}*.csv',
        f'*{patient_id}*_labels.csv',
    ]
    label_file = None
    for pat in patterns:
        candidates = list(label_dir.glob(pat))
        if candidates:
            label_file = candidates[0]
            break

    if label_file is None:
        return []

    df = pd.read_csv(label_file)
    if 'label' not in df.columns:
        return []

    ictal_rows = df[df['label'] == 'ictal']
    if ictal_rows.empty:
        return []

    return list(zip(ictal_rows['start_time'].values,
                    ictal_rows['end_time'].values))


# ─── Segmentasi satu rekaman ─────────────────────────────────

def segment_recording(
    data: np.ndarray,
    patient_id: str,
    session_id: str,
    ictal_intervals: list,
    sfreq: int = SFREQ,
) -> tuple:
    """
    Segmentasi dengan ictal-first backward labeling.

    Returns
    -------
    segments   : list of dict
    n_pool     : int — jumlah segmen non-ictal pool
    n_inter    : int — jumlah segmen interictal (label 0)
    n_preictal : int — jumlah segmen preictal   (label 1)
    onset_s    : float — detik onset ictal (atau durasi rekaman jika tidak ada)
    """
    n_ch, n_samples = data.shape
    n_total_segs    = n_samples // SEG_SAMPLES

    # ── Tentukan onset ictal pertama ────────────────────────
    has_ictal = len(ictal_intervals) > 0
    if has_ictal:
        onset_s   = float(min(t0 for t0, _ in ictal_intervals))
        onset_seg = int(onset_s * sfreq) // SEG_SAMPLES
    else:
        # Non-epilepsi: seluruh rekaman adalah pool
        onset_s   = n_samples / sfreq
        onset_seg = n_total_segs

    # ── Helper: cek overlap segmen dengan interval ictal ────
    def seg_overlaps_ictal(seg_start_s: float, seg_end_s: float) -> bool:
        for (ic_s, ic_e) in ictal_intervals:
            if seg_start_s < ic_e and seg_end_s > ic_s:
                return True
        return False

    # ── Kumpulkan index segmen non-ictal (sebelum onset) ────
    non_ictal_indices = []
    for i in range(min(onset_seg, n_total_segs)):
        start_s = (i * SEG_SAMPLES) / sfreq
        end_s   = start_s + SEG_SAMPLES / sfreq
        if not seg_overlaps_ictal(start_s, end_s):
            non_ictal_indices.append(i)

    n_pool  = len(non_ictal_indices)

    if n_pool == 0:
        return [], 0, 0, 0, onset_s

    # ── Split 30/70 dihitung MUNDUR dari onset ───────────────
    # non_ictal_indices urut dari awal rekaman:
    #   index kecil = jauh dari onset  → interictal (30%)
    #   index besar = dekat onset      → preictal   (70%)
    n_inter   = max(1, round(n_pool * RATIO_INTER))
    n_preictal = n_pool - n_inter

    inter_set = set(non_ictal_indices[:n_inter])   # 30% awal
    # sisa 70% otomatis jadi preictal

    # ── Buat list segmen ────────────────────────────────────
    segments = []
    for i in non_ictal_indices:
        start_samp = i * SEG_SAMPLES
        end_samp   = start_samp + SEG_SAMPLES
        seg_data   = data[:, start_samp:end_samp]
        label      = 0 if i in inter_set else 1

        segments.append({
            'patient_id':   patient_id,
            'session_id':   session_id,
            'seg_global':   i,
            'start_sample': start_samp,
            'end_sample':   end_samp,
            'start_time':   start_samp / sfreq,
            'end_time':     end_samp   / sfreq,
            'onset_s':      onset_s,
            'has_ictal':    int(has_ictal),
            'label':        label,
            'data':         seg_data,
        })

    return segments, n_pool, n_inter, n_preictal, onset_s


# ─── Canonical shape helper ──────────────────────────────────

def to_canonical(arr: np.ndarray, n_ch: int, n_samp: int) -> np.ndarray:
    """Zero-pad atau truncate arr ke (n_ch, n_samp)."""
    out       = np.zeros((n_ch, n_samp), dtype=arr.dtype)
    ch_take   = min(arr.shape[0], n_ch)
    samp_take = min(arr.shape[1], n_samp)
    out[:ch_take, :samp_take] = arr[:ch_take, :samp_take]
    return out


# ─── Main ────────────────────────────────────────────────────

def main():
    print('=' * 65)
    print('  Script 2 — Segmentasi Ictal-First Backward Labeling')
    print('=' * 65)
    print(f'  Rasio: {int(RATIO_INTER*100)}% interictal | '
          f'{int(RATIO_PREICT*100)}% preictal | ictal = di-skip')
    print('=' * 65)

    pkl_path = OUTPUT_DIR / 'preprocessed_data.pkl'
    if not pkl_path.exists():
        print(f'  ERROR: {pkl_path} tidak ditemukan.')
        print('  Jalankan Script 1 terlebih dahulu.')
        return

    raw_data, meta_bundle, split_info = load_preprocessed(pkl_path)

    all_segments = []
    summary      = []

    for (patient_id, session_id), data in sorted(raw_data.items()):
        ictal_ivs = get_ictal_intervals(patient_id, session_id, LABEL_DIR)
        has_ictal = len(ictal_ivs) > 0

        result = segment_recording(data, patient_id, session_id, ictal_ivs)
        segs, n_pool, n_inter, n_prect, onset_s = result

        if not segs:
            print(f'  {patient_id}/{session_id} | SKIP (tidak ada segmen valid)')
            continue

        all_segments.extend(segs)

        n0 = sum(1 for s in segs if s['label'] == 0)
        n1 = sum(1 for s in segs if s['label'] == 1)

        print(f'  {patient_id}/{session_id} | '
              f'ictal={has_ictal} | onset={onset_s:.0f}s | '
              f'pool={n_pool} | inter(0)={n0} | preictal(1)={n1}')

        summary.append({
            'patient_id':  patient_id,
            'session_id':  session_id,
            'has_ictal':   has_ictal,
            'onset_s':     round(onset_s, 2),
            'n_pool':      n_pool,
            'n_segments':  len(segs),
            'n_label0':    n0,
            'n_label1':    n1,
        })

    total   = len(all_segments)
    total_0 = sum(1 for s in all_segments if s['label'] == 0)
    total_1 = sum(1 for s in all_segments if s['label'] == 1)

    print()
    print('─' * 65)
    print(f'  Total segmen      : {total}')
    print(f'  Label 0 (inter)   : {total_0}  ({100*total_0/max(total,1):.1f}%)')
    print(f'  Label 1 (preictal): {total_1}  ({100*total_1/max(total,1):.1f}%)')
    print(f'  Segmen ictal      : di-skip (tidak masuk dataset)')

    # ── Canonical shape ──────────────────────────────────────
    all_shapes      = [s['data'].shape for s in all_segments]
    shape_counter   = Counter(all_shapes)
    canonical_shape = shape_counter.most_common(1)[0][0]
    n_ch_c, n_s_c   = canonical_shape

    varied = [sh for sh in all_shapes if sh != canonical_shape]
    print(f'\n  Canonical shape : ({n_ch_c}, {n_s_c})')
    if varied:
        print(f'  Shape berbeda   : {len(varied)} segmen (di-pad/truncate)')

    seg_data_only = [
        to_canonical(s['data'], n_ch_c, n_s_c) for s in all_segments
    ]
    seg_meta_only = [
        {k: v for k, v in s.items() if k != 'data'} for s in all_segments
    ]

    stacked = np.stack(seg_data_only)   # (N, n_ch, 1280)
    print(f'  Stack shape     : {stacked.shape}')

    # ── Simpan ───────────────────────────────────────────────
    seg_pkl = OUTPUT_DIR / 'segments.pkl'
    with open(seg_pkl, 'wb') as f:
        pickle.dump({
            'data':            stacked,
            'meta':            seg_meta_only,
            'split':           split_info,
            'canonical_shape': canonical_shape,
        }, f)
    print(f'\n  Segmen disimpan : {seg_pkl}')

    df_summary = pd.DataFrame(summary)
    csv_path   = OUTPUT_DIR / 'segments_meta.csv'
    df_summary.to_csv(csv_path, index=False)
    print(f'  Meta disimpan   : {csv_path}')
    print('=' * 65)


if __name__ == '__main__':
    main()