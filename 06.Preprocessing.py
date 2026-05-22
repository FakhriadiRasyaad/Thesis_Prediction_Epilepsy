#!/usr/bin/env python3
"""
Script 1 — Pre-processing & Data Splitting
===========================================
Pipeline:
  1. Load EDF multi-file per sesi
  2. Pilih 20 channel target (fuzzy match)
  3. Resample → 256 Hz
  4. Bandpass filter 0.5–45 Hz + Notch 50 Hz
  5. ICA artifact removal (eye blink, otot)
  6. GroupShuffleSplit 70:30 berdasarkan patient_id (no data leakage)

Input  : BASE_DIR  — root folder berisi subfolder per sesi
         Format folder: train_PATIENTID_sXXX_YYYY_montage
Output : preprocessed_data.pkl  — dict {patient_id: {session_id: raw}}
         split_info.json         — {train: [...], test: [...]} patient list
"""

import re
import json
import pickle
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
from collections import defaultdict

import numpy as np
import mne
from sklearn.model_selection import GroupShuffleSplit

# ─── Konfigurasi ─────────────────────────────────────────────
BASE_DIR    = Path(r'D:\TUSZ_OUTPUT\Pemisah_EDF')
OUTPUT_DIR  = BASE_DIR / 'pipeline_output'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SFREQ  = 256.0
BANDPASS      = (0.5, 45.0)
NOTCH_FREQ    = 50.0
ICA_N_COMP    = 15        # jumlah komponen ICA
TEST_SIZE     = 0.30
RANDOM_STATE  = 42

# 20 Channel target (nama kanonical tanpa prefix/suffix)
CHANNELS_TARGET = [
    'P4-O2', 'P3-O1', 'F4-C4', 'FP1-F3', 'T4-T6',
    'CZ-C4', 'F8-T4', 'C3-CZ', 'FP2-F4', 'C4-P4',
    'T6-O2', 'T3-C3', 'C3-P3', 'F3-C3', 'C4-T4',
    'T5-O1', 'FP2-F8', 'T3-T5', 'F7-T3', 'FP1-F7',
]

# ─── Helpers ─────────────────────────────────────────────────

def normalize_ch(name: str) -> str:
    """Normalisasi nama channel → format 'X-Y' uppercase."""
    name = name.upper().strip()
    name = re.sub(r'^EEG\s*', '', name)
    name = re.sub(r'[-\s]?REF\s*$', '', name)
    name = re.sub(r'\s+', '', name)
    return name


def pick_target_channels(raw, targets=CHANNELS_TARGET):
    """
    Pilih channel dari raw yang cocok dengan daftar targets.
    Kembalikan list nama channel asli di raw yang cocok.
    """
    norm_map = {normalize_ch(c): c for c in raw.ch_names}
    picked = []
    for t in targets:
        key = normalize_ch(t)
        if key in norm_map:
            picked.append(norm_map[key])
    if not picked:
        # fallback: ambil semua EEG
        picked = [c for c in raw.ch_names if 'EEG' in c.upper()][:20]
        if not picked:
            picked = raw.ch_names[:20]
        print(f'    WARN: Tidak ada channel target cocok, fallback {len(picked)} ch.')
    return picked


def parse_session_folders(base_dir: Path):
    """
    Scan base_dir → {patient_id: [(session_id, folder_path), ...]}
    Format folder: train_PATIENTID_sXXX_YYYY_montage
    """
    pattern = re.compile(r'^train_([a-z0-9]+)_(s\d+_\d+)_(.+)$', re.I)
    result  = defaultdict(list)
    for folder in sorted(base_dir.iterdir()):
        if not folder.is_dir():
            continue
        m = pattern.match(folder.name)
        if m:
            result[m.group(1)].append((m.group(2), folder))
    return result


# ─── Preprocessing satu sesi ─────────────────────────────────

def preprocess_session(folder_path: Path) -> mne.io.BaseRaw | None:
    """
    Load EDF, resample, filter, ICA.
    Kembalikan mne.Raw yang telah diproses (channel = 20 target).
    """
    edfs = sorted(folder_path.glob('*.edf'))
    if not edfs:
        return None

    # Load & concat
    raws = [mne.io.read_raw_edf(str(e), preload=False, verbose=False) for e in edfs]
    raw  = raws[0] if len(raws) == 1 else mne.concatenate_raws(raws, verbose=False)
    raw.load_data(verbose=False)

    # Pilih channel target
    ch_pick = pick_target_channels(raw)
    raw.pick_channels(ch_pick)

    # Pastikan tipe channel diset ke EEG agar MNE tahu ini EEG
    raw.set_channel_types({c: 'eeg' for c in raw.ch_names})

    # ── 1. Resample ─────────────────────────────────────────
    if raw.info['sfreq'] != TARGET_SFREQ:
        raw.resample(TARGET_SFREQ, verbose=False)

    # ── 2. Bandpass + Notch ─────────────────────────────────
    raw.filter(BANDPASS[0], BANDPASS[1], method='iir',
               iir_params=dict(order=4, ftype='butter'), verbose=False)
    raw.notch_filter(NOTCH_FREQ, method='iir', verbose=False)

    # ── 3. ICA — Artifact Removal ───────────────────────────
    n_comp = min(ICA_N_COMP, len(raw.ch_names) - 1)
    ica = mne.preprocessing.ICA(
        n_components=n_comp,
        method='fastica',
        random_state=RANDOM_STATE,
        max_iter='auto',
        verbose=False,
    )
    ica.fit(raw, verbose=False)

    # Auto-detect artefak eye blink via channel frontal jika ada
    frontal_cands = ['FP1-F3', 'FP2-F4', 'FP1-F7', 'FP2-F8']
    eog_ch = None
    norm_map = {normalize_ch(c): c for c in raw.ch_names}
    for cand in frontal_cands:
        if normalize_ch(cand) in norm_map:
            eog_ch = norm_map[normalize_ch(cand)]
            break

    exclude_idx = []
    if eog_ch:
        try:
            eog_idx, _ = ica.find_bads_eog(raw, ch_name=eog_ch, verbose=False)
            exclude_idx.extend(eog_idx[:2])   # maksimal 2 komponen EOG
        except Exception:
            pass

    # Fallback: tandai komponen dengan variance tertinggi jika frontal tidak ada
    if not exclude_idx:
        comp_var = np.var(ica.get_components(), axis=0)
        exclude_idx = [int(np.argmax(comp_var))]

    ica.exclude = list(set(exclude_idx))
    ica.apply(raw, verbose=False)

    return raw


# ─── Main ────────────────────────────────────────────────────

def main():
    print('=' * 60)
    print('  Script 1 — Pre-processing & Data Splitting')
    print('=' * 60)

    sessions_map = parse_session_folders(BASE_DIR)
    print(f'  Ditemukan {len(sessions_map)} pasien.')

    all_raws = {}       # {(patient_id, session_id): raw}
    group_labels = []   # untuk GroupShuffleSplit

    for patient_id, sessions in sorted(sessions_map.items()):
        for session_id, folder_path in sessions:
            key = (patient_id, session_id)
            print(f'  Processing {patient_id} / {session_id} ...')
            try:
                raw = preprocess_session(folder_path)
                if raw is not None:
                    all_raws[key] = raw
                    group_labels.append(patient_id)
                    print(f'    OK — {raw.info["sfreq"]} Hz, '
                          f'{len(raw.ch_names)} ch, '
                          f'{raw.times[-1]:.1f} s')
            except Exception as e:
                print(f'    ERROR: {e}')

    if not all_raws:
        print('  Tidak ada data yang berhasil diproses.')
        return

    # ── GroupShuffleSplit 70:30 ──────────────────────────────
    keys   = list(all_raws.keys())
    groups = np.array([k[0] for k in keys])   # patient_id sebagai group

    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE,
                             random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(keys, groups=groups))

    train_keys = [keys[i] for i in train_idx]
    test_keys  = [keys[i] for i in test_idx]

    train_patients = sorted(set(k[0] for k in train_keys))
    test_patients  = sorted(set(k[0] for k in test_keys))

    print(f'\n  Split selesai:')
    print(f'    Train: {len(train_patients)} pasien, {len(train_keys)} sesi')
    print(f'    Test : {len(test_patients)} pasien, {len(test_keys)} sesi')

    # Simpan split info
    split_info = {
        'train_patients': train_patients,
        'test_patients':  test_patients,
        'train_sessions': [list(k) for k in train_keys],
        'test_sessions':  [list(k) for k in test_keys],
    }
    split_path = OUTPUT_DIR / 'split_info.json'
    with open(split_path, 'w') as f:
        json.dump(split_info, f, indent=2)
    print(f'  Split info disimpan: {split_path}')

    # Simpan preprocessed raws
    pkl_path = OUTPUT_DIR / 'preprocessed_data.pkl'
    save_data = {k: v.get_data() for k, v in all_raws.items()}
    meta_data = {k: {'sfreq': v.info['sfreq'], 'ch_names': v.ch_names}
                 for k, v in all_raws.items()}
    with open(pkl_path, 'wb') as f:
        pickle.dump({'data': save_data, 'meta': meta_data, 'split': split_info}, f)
    print(f'  Data preprocessed disimpan: {pkl_path}')
    print('=' * 60)


if __name__ == '__main__':
    main()