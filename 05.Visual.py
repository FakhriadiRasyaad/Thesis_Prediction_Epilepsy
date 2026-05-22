#!/usr/bin/env python3
"""
Visualisasi Per-Sesi: Time-Frequency Domain EEG
================================================
Input    : D:\TUSZ_OUTPUT\Pemisah_EDF
           Format folder: train_PATIENTID_sXXX_YYYY_montage
           Contoh: train_aaaaaalq_s002_2003_02_tcp_le
                   train_aaaaafjw_s001_2007_03_tcp_ar_a

Output   : 1 file PNG per sesi per pasien, masing-masing berisi 5 panel:
            (1) Overview Timeline  – multi-channel raw + band-power shading
            (2) Raw Signal: Interictal vs Preictal vs Ictal (side-by-side)
            (3) STFT Spectrogram   – per fase, 30 detik
            (4) PSD Comparison     – Welch, linear + log
            (5) Band-Power & Statistical Boxplot

Script auto-detect semua pasien & sesi dari BASE_DIR.
"""

import warnings
warnings.filterwarnings('ignore')

import re
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from scipy.signal import welch, spectrogram
from scipy.ndimage import uniform_filter1d
from scipy.stats import kruskal
import mne

# ─── Konfigurasi global ──────────────────────────────────────
BASE_DIR    = Path(r'D:\TUSZ_OUTPUT\Pemisah_EDF')
OUTPUT_DIR  = BASE_DIR / 'D:\TUSZ_OUTPUT\Pemisah_EDF\Visual'
LABEL_DIR   = BASE_DIR / 'D:\TUSZ_OUTPUT\Pemisah_EDF\labels'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SFREQ = 250.0
BANDPASS     = (0.5, 70.0)
SEG_DUR_S    = 30.0

# ── 20 Channel yang ditampilkan (urutan prioritas) ───────────
# Script akan mencari channel ini dalam berbagai format nama EEG
CHANNELS_TARGET = [
    'P4-O2', 'P3-O1', 'F4-C4', 'FP1-F3', 'T4-T6',
    'CZ-C4', 'F8-T4', 'C3-CZ', 'FP2-F4', 'C4-P4',
    'T6-O2', 'T3-C3', 'C3-P3', 'F3-C3', 'C4-T4',
    'T5-O1', 'FP2-F8', 'T3-T5', 'F7-T3', 'FP1-F7',
]

# Channel utama untuk spectrogram/PSD (fallback otomatis jika tidak ada)
CHANNEL_SPEC_PREF = 'CZ-C4'

BANDS = {
    'Delta (0.5–4 Hz)': (0.5,  4.0),
    'Theta (4–8 Hz)':   (4.0,  8.0),
    'Alpha (8–13 Hz)':  (8.0, 13.0),
    'Beta (13–30 Hz)':  (13.0, 30.0),
    'Gamma (30–70 Hz)': (30.0, 70.0),
}
BAND_COLORS = ['#1A237E', '#00695C', '#1B5E20', '#BF360C', '#4A148C']

LABEL_COLORS = {
    'interictal': '#2196F3',
    'preictal':   '#FF9800',
    'ictal':      '#F44336',
    'postictal':  '#9C27B0',
}
LABEL_ALPHA = {
    'interictal': 0.18,
    'preictal':   0.28,
    'ictal':      0.38,
    'postictal':  0.18,
}

# ─── Auto-detect pasien & sesi dari BASE_DIR ─────────────────

def parse_session_folders(base_dir: Path):
    """
    Scan BASE_DIR untuk folder dengan format:
        train_PATIENTID_sXXX_YYYY_montage
    
    Returns dict: {patient_id: [(session_id, montage, folder_path), ...]}
    """
    pattern = re.compile(
        r'^train_([a-z0-9]+)_(s\d+_\d+)_(.+)$', re.IGNORECASE
    )
    result = defaultdict(list)
    
    for folder in sorted(base_dir.iterdir()):
        if not folder.is_dir():
            continue
        m = pattern.match(folder.name)
        if m:
            patient_id  = m.group(1)
            session_id  = m.group(2)   # e.g. s002_2003
            montage     = m.group(3)   # e.g. 02_tcp_le
            result[patient_id].append((session_id, montage, folder))
    
    return result


# ─── Channel matching helper ─────────────────────────────────

def normalize_ch(name: str) -> str:
    """Normalisasi nama channel ke format X-Y tanpa prefix/suffix."""
    name = name.upper().strip()
    # Hapus prefix umum: EEG, REF, dsb.
    name = re.sub(r'^EEG\s*', '', name)
    name = re.sub(r'-REF\s*$', '', name)
    name = re.sub(r'\s+', '', name)
    return name


def match_channels(ch_names_raw, targets):
    """
    Cocokkan channel dari EDF ke daftar target.
    Kembalikan list nama channel EDF yang cocok (dalam urutan target).
    """
    norm_map = {normalize_ch(c): c for c in ch_names_raw}
    matched = []
    for t in targets:
        key = normalize_ch(t)
        if key in norm_map:
            matched.append(norm_map[key])
    return matched


def main_channel_idx(ch_names_raw, preferred=CHANNEL_SPEC_PREF):
    """Cari index channel utama untuk spectrogram."""
    norm_map = {normalize_ch(c): i for i, c in enumerate(ch_names_raw)}
    # Coba preferred dulu
    key = normalize_ch(preferred)
    if key in norm_map:
        return norm_map[key]
    # Fallback ke channel lain dari target list
    for t in CHANNELS_TARGET:
        k = normalize_ch(t)
        if k in norm_map:
            return norm_map[k]
    # Fallback ke tengah
    return len(ch_names_raw) // 2


# ─── Helper umum ─────────────────────────────────────────────

def legend_patches():
    return [
        mpatches.Patch(color=LABEL_COLORS['interictal'], alpha=0.7, label='Interictal'),
        mpatches.Patch(color=LABEL_COLORS['preictal'],   alpha=0.8, label='Pre-ictal'),
        mpatches.Patch(color=LABEL_COLORS['ictal'],      alpha=0.9, label='Ictal'),
        mpatches.Patch(color=LABEL_COLORS['postictal'],  alpha=0.7, label='Post-ictal'),
    ]


def shade_labels(ax, label_df):
    for _, r in label_df.iterrows():
        ax.axvspan(r['start_time'], r['end_time'],
                   color=LABEL_COLORS.get(r['label'], '#AAA'),
                   alpha=LABEL_ALPHA.get(r['label'], 0.1), linewidth=0)


def mark_onsets(ax, label_df, lw=1.4):
    seen = set()
    for _, r in label_df[label_df['label'] == 'ictal'].iterrows():
        t = r['seizure_onset_time']
        if pd.notna(t) and t not in seen:
            ax.axvline(t, color='#B71C1C', lw=lw, ls='--', alpha=0.9, zorder=5)
            seen.add(t)


def get_seg(data, sfreq, t0, t1):
    s0 = int(t0 * sfreq)
    s1 = min(int(t1 * sfreq), data.shape[1])
    return data[:, s0:s1]


def rolling_band_power(sig, sfreq, band, win_s=4.0, step_s=2.0):
    wn = int(win_s  * sfreq)
    sn = int(step_s * sfreq)
    ts, ps = [], []
    for i in range(0, len(sig) - wn, sn):
        f, p = welch(sig[i:i+wn], fs=sfreq, nperseg=wn)
        m = (f >= band[0]) & (f <= band[1])
        ps.append(np.mean(p[m]))
        ts.append((i + wn/2) / sfreq)
    return np.array(ts), np.array(ps)


# ─── Load session dari folder langsung ───────────────────────

def load_session_from_folder(folder_path: Path, target_sfreq, bandpass):
    """
    Load semua EDF dalam satu folder sesi, concat, resample, filter.
    """
    edfs = sorted(folder_path.glob('*.edf'))
    if not edfs:
        raise FileNotFoundError(f'Tidak ada EDF di {folder_path}')

    raws = [mne.io.read_raw_edf(str(e), preload=False, verbose=False) for e in edfs]
    if len(raws) == 1:
        raw = raws[0]
    else:
        raw = mne.concatenate_raws(raws, preload=False, verbose=False)

    raw.load_data(verbose=False)

    if raw.info['sfreq'] != target_sfreq:
        raw.resample(target_sfreq, verbose=False)

    raw.filter(bandpass[0], bandpass[1], method='iir', verbose=False)
    return raw


# ═══════════════════════════════════════════════════════════════
#  RENDER SATU SESI → SATU FILE PNG
# ═══════════════════════════════════════════════════════════════

def render_session(patient_id, session_id, folder_path, label_df, output_dir):

    print(f'\n  [{patient_id}/{session_id}] Loading EDF dari {folder_path.name}...')
    raw   = load_session_from_folder(folder_path, TARGET_SFREQ, BANDPASS)
    sfreq = raw.info['sfreq']
    data  = raw.get_data()
    ch_names  = raw.ch_names
    total_s   = data.shape[1] / sfreq
    t_axis    = np.arange(data.shape[1]) / sfreq

    # Cocokkan channel target ke channel yang tersedia di EDF
    ch_viz_raw = match_channels(ch_names, CHANNELS_TARGET)
    if not ch_viz_raw:
        ch_viz_raw = ch_names[:min(6, len(ch_names))]
        print(f'  [{session_id}] PERINGATAN: Tidak ada channel target ditemukan, '
              f'pakai {len(ch_viz_raw)} channel pertama.')
    else:
        print(f'  [{session_id}] Channel cocok: {[normalize_ch(c) for c in ch_viz_raw]}')

    ch_main_idx = main_channel_idx(ch_names)
    ch_main_name = normalize_ch(ch_names[ch_main_idx])
    sig_main = data[ch_main_idx]

    n_pre = (label_df['label'] == 'preictal').sum()
    n_ict = (label_df['label'] == 'ictal').sum()
    print(f'  [{session_id}] {total_s/60:.1f} min | {n_pre} preictal rows | '
          f'{n_ict} ictal rows | ch_main={ch_main_name}')

    # ── Pilih segmen representatif ──────────────────────────
    rows_inter = label_df[label_df['label'] == 'interictal']
    rows_pre   = label_df[label_df['label'] == 'preictal']
    rows_ict   = label_df[label_df['label'] == 'ictal']

    def best_seg_start(rows, dur=SEG_DUR_S, from_end=False):
        if rows.empty:
            return None
        r = rows.loc[rows['duration'].idxmax()] if 'duration' in rows.columns else rows.iloc[0]
        t0 = r['start_time']
        t1 = r['end_time']
        if from_end:
            return max(t0, t1 - dur)
        return t0

    t_inter = best_seg_start(rows_inter)
    t_pre   = best_seg_start(rows_pre, from_end=True)
    t_ict   = rows_ict.iloc[0]['start_time'] if not rows_ict.empty else None

    def extract(t0):
        if t0 is None:
            return None
        seg = get_seg(data, sfreq, t0, t0 + SEG_DUR_S)
        return seg if seg.shape[1] > int(sfreq * 2) else None

    seg_inter = extract(t_inter)
    seg_pre   = extract(t_pre)
    seg_ict   = extract(t_ict)

    phase_data = [
        ('Interictal',  seg_inter, '#2196F3', t_inter),
        ('Pre-ictal\n(30s sebelum seizure)', seg_pre, '#FF9800', t_pre),
        ('Ictal\n(onset seizure)', seg_ict,  '#F44336', t_ict),
    ]
    phase_data = [(n, s, c, t) for n, s, c, t in phase_data if s is not None]

    if not phase_data:
        print(f'  [{session_id}] Tidak ada segmen valid, skip.')
        return None

    # ── Rolling band power ──────────────────────────────────
    print(f'  [{session_id}] Computing band power...')
    band_series = {}
    for bname, (fl, fh) in BANDS.items():
        bt, bp = rolling_band_power(sig_main, sfreq, (fl, fh))
        band_series[bname] = (bt, 10 * np.log10(bp + 1e-12))

    # ── Figure layout ───────────────────────────────────────
    n_ch_ov = min(len(ch_viz_raw), 5)
    n_rows_p1 = n_ch_ov + 1

    fig = plt.figure(figsize=(22, 38), constrained_layout=False)
    fig.patch.set_facecolor('#FAFAFA')

    gs_main = gridspec.GridSpec(
        5, 1, figure=fig,
        hspace=0.55,
        height_ratios=[n_rows_p1 * 1.4, 3.5, 2.5, 2.5, 3.5],
        top=0.96, bottom=0.03, left=0.08, right=0.97
    )

    # ── Supertitle ──────────────────────────────────────────
    n_seizures  = (label_df['label'] == 'ictal').sum()
    onset_col   = 'seizure_onset_time' if 'seizure_onset_time' in label_df.columns else None
    onset_times = []
    if onset_col:
        onset_times = sorted(
            label_df[label_df['label'] == 'ictal'][onset_col].dropna().unique()
        )
    onsets_str = ', '.join(f'{t:.0f}s' for t in onset_times[:6])
    if len(onset_times) > 6:
        onsets_str += f' ... (+{len(onset_times)-6} lagi)'

    fig.suptitle(
        f'Visualisasi EEG — Patient: {patient_id}  |  Session: {session_id}\n'
        f'Durasi: {total_s/60:.1f} menit  |  {n_seizures} seizure events\n'
        f'Ch. Spectrogram: {ch_main_name}  |  Onset (s): {onsets_str or "N/A"}',
        fontsize=13, fontweight='bold', y=0.985, color='#1A1A2E'
    )

    # ════════════════════════════════════════════════════════
    #  PANEL 1 — OVERVIEW TIMELINE
    # ════════════════════════════════════════════════════════
    gs_p1 = gridspec.GridSpecFromSubplotSpec(
        n_rows_p1, 1, subplot_spec=gs_main[0], hspace=0.04)
    axes_p1 = [fig.add_subplot(gs_p1[i]) for i in range(n_rows_p1)]

    for ax in axes_p1:
        shade_labels(ax, label_df)
        if onset_col:
            mark_onsets(ax, label_df)

    ds = max(1, int(sfreq / 100))
    t_ds = t_axis[::ds]

    for i, ch_name in enumerate(ch_viz_raw[:n_ch_ov]):
        ax = axes_p1[i]
        ch_i = ch_names.index(ch_name)
        sig  = data[ch_i, ::ds]
        amp  = np.percentile(np.abs(sig), 95) or 1
        ax.plot(t_ds, sig / amp, 'k-', lw=0.3, alpha=0.82)
        ax.set_ylabel(normalize_ch(ch_name),
                      fontsize=8, rotation=0, labelpad=46, va='center')
        ax.set_yticks([])
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.set_xlim(0, total_s)
        if i == 0:
            ax.set_title('Panel 1 — Overview Timeline (multi-channel raw + delta power)',
                         fontsize=10, loc='left', pad=4, color='#37474F')
            ax.legend(handles=legend_patches(), loc='upper right',
                      fontsize=8, framealpha=0.88, ncol=4)

    ax_d = axes_p1[-1]
    bt, bp_delta = band_series['Delta (0.5–4 Hz)']
    bp_sm = uniform_filter1d(bp_delta, size=5)
    ax_d.fill_between(bt, bp_delta, alpha=0.3, color=BAND_COLORS[0])
    ax_d.plot(bt, bp_sm, color=BAND_COLORS[0], lw=1.0)
    ax_d.set_ylabel('Δ Power\n(dB)', fontsize=7.5, rotation=0, labelpad=46, va='center')
    ax_d.spines[['top', 'right']].set_visible(False)
    ax_d.set_xlim(0, total_s)
    ax_d.set_xlabel('Waktu (detik)', fontsize=9)

    xt = list(range(0, int(total_s), max(60, int(total_s / 12))))
    axes_p1[-1].set_xticks(xt)
    axes_p1[-1].set_xticklabels([f'{x//60}m{x%60:02d}s' for x in xt], fontsize=7)
    for ax in axes_p1[:-1]:
        ax.set_xticks([])

    # ════════════════════════════════════════════════════════
    #  PANEL 2 — RAW SIGNAL COMPARISON
    # ════════════════════════════════════════════════════════
    n_ch_raw   = min(3, n_ch_ov)
    n_cols_raw = len(phase_data)

    gs_p2 = gridspec.GridSpecFromSubplotSpec(
        n_ch_raw, n_cols_raw, subplot_spec=gs_main[1],
        hspace=0.12, wspace=0.08)
    axes_p2 = [[fig.add_subplot(gs_p2[r, c])
                for c in range(n_cols_raw)] for r in range(n_ch_raw)]

    t30 = np.arange(int(SEG_DUR_S * sfreq)) / sfreq

    for col, (ph_name, seg, clr, _) in enumerate(phase_data):
        for row, ch_name in enumerate(ch_viz_raw[:n_ch_raw]):
            ax = axes_p2[row][col]
            ch_i_local = ch_names.index(ch_name) if ch_name in ch_names else 0
            ch_i_seg   = min(ch_i_local, seg.shape[0] - 1)
            sig = seg[ch_i_seg, :int(SEG_DUR_S * sfreq)]
            ax.set_facecolor(clr + '15')
            ax.plot(t30[:len(sig)], sig * 1e6, lw=0.6, color=clr, alpha=0.9)
            ax.spines[['top', 'right']].set_visible(False)
            if row == 0:
                ax.set_title(ph_name, fontsize=10, fontweight='bold', color=clr, pad=4)
            if col == 0:
                ax.set_ylabel(normalize_ch(ch_name), fontsize=9)
            if row < n_ch_raw - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel('Waktu (s)', fontsize=8)
            if row == 0 and col == 0:
                ax.set_title(f'Panel 2 — Raw Signal (30 detik per fase)\n{ph_name}',
                             fontsize=9, color='#37474F', pad=4)

    # ════════════════════════════════════════════════════════
    #  PANEL 3 — SPECTROGRAM (STFT) PER FASE
    # ════════════════════════════════════════════════════════
    gs_p3 = gridspec.GridSpecFromSubplotSpec(
        1, n_cols_raw, subplot_spec=gs_main[2], wspace=0.12)

    nperseg_s  = int(sfreq * 0.5)
    noverlap_s = int(nperseg_s * 0.75)

    for col, (ph_name, seg, clr, _) in enumerate(phase_data):
        ax = fig.add_subplot(gs_p3[col])
        ch_i_seg = min(ch_main_idx, seg.shape[0] - 1)
        sig = seg[ch_i_seg, :int(SEG_DUR_S * sfreq)]

        f_s, t_s, Sxx = spectrogram(sig, fs=sfreq,
                                     nperseg=nperseg_s, noverlap=noverlap_s)
        fmask = f_s <= 70
        Sdb = 10 * np.log10(np.abs(Sxx[fmask]) + 1e-12)

        im = ax.pcolormesh(t_s, f_s[fmask], Sdb, shading='gouraud',
                           cmap='inferno',
                           vmin=np.percentile(Sdb, 5),
                           vmax=np.percentile(Sdb, 99))
        for fb in [4, 8, 13, 30]:
            ax.axhline(fb, color='white', lw=0.5, ls='--', alpha=0.45)
        ax.set_title(ph_name, fontsize=10, fontweight='bold', color=clr, pad=3)
        ax.set_xlabel('Waktu (s)', fontsize=8)
        if col == 0:
            ax.set_ylabel('Frekuensi (Hz)', fontsize=9)
            ax.set_title(f'Panel 3 — Spectrogram STFT\n{ph_name}',
                         fontsize=9, color='#37474F', pad=3)
        for bl, yp in [('δ',2),('θ',6),('α',10.5),('β',21.5),('γ',50)]:
            ax.text(t_s[-1]*1.02, yp, bl, fontsize=8, va='center',
                    color='white', fontweight='bold')
        cb = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label('dB', fontsize=7)

    # ════════════════════════════════════════════════════════
    #  PANEL 4 — PSD COMPARISON
    # ════════════════════════════════════════════════════════
    gs_p4 = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_main[3], wspace=0.28)
    ax_psd_lin = fig.add_subplot(gs_p4[0])
    ax_psd_log = fig.add_subplot(gs_p4[1])

    psd_styles = [('-', 2.0), ('--', 2.0), (':', 2.2)]
    for (ph_name, seg, clr, _), (ls, lw) in zip(phase_data, psd_styles):
        ch_i_seg = min(ch_main_idx, seg.shape[0] - 1)
        sig = seg[ch_i_seg, :int(SEG_DUR_S * sfreq)]
        ff, pp = welch(sig, fs=sfreq, nperseg=int(sfreq * 4))
        mask = ff <= 70
        label_ph = ph_name.replace('\n', ' ')
        ax_psd_lin.plot(ff[mask], pp[mask], lw=lw, color=clr, ls=ls,
                        label=label_ph, alpha=0.9)
        ax_psd_log.semilogy(ff[mask], pp[mask], lw=lw, color=clr, ls=ls,
                            label=label_ph, alpha=0.9)

    for axp in [ax_psd_lin, ax_psd_log]:
        for fb in [4, 8, 13, 30]:
            axp.axvline(fb, color='gray', lw=0.6, ls=':', alpha=0.5)
        axp.set_xlabel('Frekuensi (Hz)', fontsize=9)
        axp.legend(fontsize=8, framealpha=0.85)
        axp.spines[['top', 'right']].set_visible(False)
        try:
            ylim = axp.get_ylim()
            for bl, xp in [('δ',2),('θ',6),('α',10.5),('β',21.5),('γ',50)]:
                axp.text(xp, ylim[1] * 0.92, bl, fontsize=8, ha='center',
                         color='gray', style='italic')
        except Exception:
            pass

    ax_psd_lin.set_ylabel('PSD (V²/Hz)', fontsize=9)
    ax_psd_log.set_ylabel('PSD (log scale)', fontsize=9)
    ax_psd_lin.set_title('Panel 4 — PSD Comparison (Linear)', fontsize=9,
                         loc='left', color='#37474F', pad=4)
    ax_psd_log.set_title('PSD Comparison (Log Scale)', fontsize=9,
                         loc='left', color='#37474F', pad=4)

    # ════════════════════════════════════════════════════════
    #  PANEL 5 — BAND POWER TIME SERIES + STATISTICAL BOXPLOT
    # ════════════════════════════════════════════════════════
    n_bands = len(BANDS)
    gs_p5 = gridspec.GridSpecFromSubplotSpec(
        2, n_bands, subplot_spec=gs_main[4],
        hspace=0.55, wspace=0.25,
        height_ratios=[1.6, 1.0])

    for bi, ((bname, (fl, fh)), bclr) in enumerate(zip(BANDS.items(), BAND_COLORS)):
        ax = fig.add_subplot(gs_p5[0, bi])
        bt, bp_db = band_series[bname]
        bp_sm = uniform_filter1d(bp_db, size=5)
        shade_labels(ax, label_df)
        if onset_col:
            mark_onsets(ax, label_df, lw=1.0)
        ax.fill_between(bt, bp_db, alpha=0.3, color=bclr)
        ax.plot(bt, bp_sm, color=bclr, lw=1.1, alpha=0.95)
        ax.set_xlim(0, total_s)
        ax.set_title(bname, fontsize=8, fontweight='bold', color=bclr, pad=2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_ylabel('dB', fontsize=7)
        ax.set_xlabel('Waktu (s)', fontsize=7)
        ax.tick_params(labelsize=6)
        if bi == 0:
            ax.set_title(f'Panel 5 — Band Power\n{bname}', fontsize=8,
                         color='#37474F', pad=2)

    phase_keys   = ['interictal', 'preictal', 'ictal']
    phase_labels = ['Inter', 'Pre', 'Ictal']
    phase_clrs   = ['#2196F3', '#FF9800', '#F44336']

    bp_per_phase = {ph: {bn: [] for bn in BANDS} for ph in phase_keys}

    for _, row in label_df.iterrows():
        ph = row['label']
        if ph not in phase_keys:
            continue
        dur = row['end_time'] - row['start_time']
        if dur < 4:
            continue
        seg_row = get_seg(data, sfreq, row['start_time'],
                          min(row['end_time'], row['start_time'] + 60))
        if seg_row.shape[1] < int(sfreq * 4):
            continue
        sig_row = seg_row[min(ch_main_idx, seg_row.shape[0]-1)]
        ff, pp = welch(sig_row, fs=sfreq, nperseg=int(sfreq * 2))
        for bname, (fl, fh) in BANDS.items():
            m = (ff >= fl) & (ff <= fh)
            bp_per_phase[ph][bname].append(
                10 * np.log10(np.mean(pp[m]) + 1e-12))

    for bi, ((bname, _), bclr) in enumerate(zip(BANDS.items(), BAND_COLORS)):
        ax = fig.add_subplot(gs_p5[1, bi])
        vals_all = [bp_per_phase[ph][bname] for ph in phase_keys]
        labs_all = [phase_labels[i] for i, ph in enumerate(phase_keys)
                    if bp_per_phase[ph][bname]]
        clrs_all = [phase_clrs[i] for i, ph in enumerate(phase_keys)
                    if bp_per_phase[ph][bname]]
        vals_all = [v for v in vals_all if v]

        if not vals_all:
            ax.set_visible(False)
            continue

        vp = ax.violinplot(vals_all, positions=range(len(vals_all)),
                           showmedians=True, showextrema=False)
        for body, clr in zip(vp['bodies'], clrs_all):
            body.set_facecolor(clr); body.set_alpha(0.55)
        vp['cmedians'].set_color('black'); vp['cmedians'].set_lw(1.8)

        bp_box = ax.boxplot(vals_all, positions=range(len(vals_all)),
                            widths=0.18, patch_artist=True,
                            medianprops=dict(color='k', lw=2),
                            whiskerprops=dict(lw=1.1),
                            capprops=dict(lw=1.1),
                            flierprops=dict(marker='o', ms=2, alpha=0.35))
        for patch, clr in zip(bp_box['boxes'], clrs_all):
            patch.set_facecolor(clr); patch.set_alpha(0.85)

        if len(vals_all) >= 2:
            try:
                _, pv = kruskal(*vals_all)
                pstr = 'p<0.001' if pv < 0.001 else f'p={pv:.3f}'
            except Exception:
                pstr = ''
            ax.set_title(pstr, fontsize=7, pad=2, color='#444')

        ax.set_xticks(range(len(labs_all)))
        ax.set_xticklabels(labs_all, fontsize=7, rotation=20, ha='right')
        ax.set_ylabel('dB', fontsize=7)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelsize=6)

    # ── Simpan ──────────────────────────────────────────────
    out_path = output_dir / f'{patient_id}_{session_id}_visualization.png'
    fig.savefig(str(out_path), dpi=140, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f'  [{session_id}] Saved → {out_path.name}  '
          f'({out_path.stat().st_size / 1024:.0f} KB)')
    return out_path


# ═══════════════════════════════════════════════════════════════
#  MAIN — Auto-scan semua pasien & sesi
# ═══════════════════════════════════════════════════════════════

def main():
    print('=' * 70)
    print(f'  EEG Visualisasi Per-Sesi — Scan dir: {BASE_DIR}')
    print('=' * 70)

    sessions_map = parse_session_folders(BASE_DIR)

    if not sessions_map:
        print('  ERROR: Tidak ada folder sesi ditemukan.')
        print('  Pastikan folder menggunakan format: train_PATIENTID_sXXX_YYYY_montage')
        return

    print(f'  Ditemukan {len(sessions_map)} pasien:')
    for pid, slist in sorted(sessions_map.items()):
        print(f'    {pid}: {len(slist)} sesi')

    results_ok  = []
    results_err = []

    for patient_id, sessions in sorted(sessions_map.items()):
        for session_id, montage, folder_path in sessions:

            # Cari label file — beberapa kemungkinan nama
            label_candidates = [
                LABEL_DIR / f'train_{patient_id}_{session_id}_labels.csv',
                LABEL_DIR / f'{patient_id}_{session_id}_labels.csv',
                folder_path / f'{patient_id}_{session_id}_labels.csv',
                folder_path / 'labels.csv',
            ]
            label_file = next((f for f in label_candidates if f.exists()), None)

            if label_file is None:
                # Buat label dummy interictal agar tetap bisa divisualisasi
                print(f'  [{patient_id}/{session_id}] Label tidak ditemukan — '
                      f'pakai label dummy interictal.')
                # Estimasi durasi dari jumlah EDF
                edfs = sorted(folder_path.glob('*.edf'))
                if not edfs:
                    print(f'  [{patient_id}/{session_id}] Tidak ada EDF, skip.')
                    continue
                # Dummy: seluruh rekaman = interictal, durasi kasar 600 detik
                label_df = pd.DataFrame([{
                    'start_time': 0.0,
                    'end_time': 600.0,
                    'label': 'interictal',
                    'duration': 600.0,
                    'seizure_onset_time': np.nan,
                }])
            else:
                label_df = pd.read_csv(label_file)
                if 'duration' not in label_df.columns:
                    label_df['duration'] = label_df['end_time'] - label_df['start_time']
                print(f'  [{patient_id}/{session_id}] Label: {label_file.name}')

            try:
                out = render_session(
                    patient_id   = patient_id,
                    session_id   = session_id,
                    folder_path  = folder_path,
                    label_df     = label_df,
                    output_dir   = OUTPUT_DIR,
                )
                if out:
                    results_ok.append(out)
            except Exception as e:
                print(f'  [{patient_id}/{session_id}] ERROR: {e}')
                import traceback; traceback.print_exc()
                results_err.append(f'{patient_id}/{session_id}: {e}')

    print()
    print('=' * 70)
    print(f'  Selesai — {len(results_ok)} berhasil | {len(results_err)} gagal')
    print(f'  Output: {OUTPUT_DIR}')
    for r in results_ok:
        print(f'    ✓ {r.name}')
    if results_err:
        print()
        print('  Gagal:')
        for e in results_err:
            print(f'    ✗ {e}')
    print('=' * 70)


if __name__ == '__main__':
    np.random.seed(42)
    main()