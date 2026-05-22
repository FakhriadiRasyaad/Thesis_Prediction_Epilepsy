#!/usr/bin/env python3
"""
Script 6 — Simulasi Sistem Alarm Kejang Dini
=============================================
Input  : pipeline_output/features_processed.pkl  (dari Script 4)
         pipeline_output/models/  (model terbaik dari Script 5)

Logika Alarm:
  Alarm terpicu (=1) pada index t jika dan hanya jika
  12 index BERTURUT-TURUT sebelumnya memiliki prediksi positif (=1).
  Dengan kata lain: alarm[t] = 1  iff  all(pred[t-12 : t]) == 1

Metrik Khusus:
  - False Alarm Rate   : jumlah alarm di periode label asli 0 / per jam
  - Detection Latency  : selisih waktu dari onset label 1 pertama hingga
                         alarm pertama terpicu (dalam detik)

Output : pipeline_output/alarm_results.csv
         pipeline_output/alarm_plots/  (per pasien/sesi)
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

# ─── Konfigurasi ─────────────────────────────────────────────
BASE_DIR    = Path(r'D:\TUSZ_OUTPUT\Pemisah_EDF')
OUTPUT_DIR  = BASE_DIR / 'pipeline_output'
MODEL_DIR   = OUTPUT_DIR / 'models'
ALARM_DIR   = OUTPUT_DIR / 'alarm_plots'
ALARM_DIR.mkdir(parents=True, exist_ok=True)

SEG_DURATION   = 5.0    # detik per segmen
CONSEC_WINDOW  = 12     # jumlah prediksi positif berturut-turut untuk trigger alarm

# ─── Logika Alarm ────────────────────────────────────────────

def compute_alarm_signal(predictions: np.ndarray,
                         consec: int = CONSEC_WINDOW) -> np.ndarray:
    """
    Hitung sinyal alarm dari array prediksi.

    Parameters
    ----------
    predictions : array-like, shape (N,), nilai 0 atau 1
    consec      : int, jumlah prediksi positif berturut-turut yang diperlukan

    Returns
    -------
    alarm : np.ndarray shape (N,), nilai 0 atau 1
        alarm[t] = 1  iff  all(predictions[t-consec : t]) == 1
                   (membutuhkan minimal `consec` index sebelumnya)
    """
    predictions = np.asarray(predictions, dtype=int)
    N     = len(predictions)
    alarm = np.zeros(N, dtype=int)

    for t in range(consec, N):
        window = predictions[t - consec: t]
        if np.all(window == 1):
            alarm[t] = 1

    return alarm


# ─── Metrik Alarm ────────────────────────────────────────────

def compute_alarm_metrics(
    y_true: np.ndarray,
    alarm:  np.ndarray,
    seg_dur_s: float = SEG_DURATION,
) -> dict:
    """
    Hitung False Alarm Rate dan Detection Latency.

    Parameters
    ----------
    y_true    : ground-truth label (0 = interictal, 1 = preictal/ictal)
    alarm     : sinyal alarm hasil compute_alarm_signal()
    seg_dur_s : durasi satu segmen dalam detik

    Returns
    -------
    dict dengan kunci:
      n_alarms_total   : total alarm yang terpicu
      n_false_alarms   : alarm di periode label 0
      n_true_alarms    : alarm di periode label 1
      interictal_hours : total durasi interictal dalam jam
      false_alarm_rate : false alarm per jam
      onset_idx        : index pertama label = 1
      first_alarm_idx  : index alarm pertama SETELAH onset
      detection_latency_s : selisih waktu (detik), None jika alarm tidak ada
    """
    y_true = np.asarray(y_true, dtype=int)
    alarm  = np.asarray(alarm,  dtype=int)

    # Hitung false alarm (alarm terpicu di periode interictal)
    n_false = int(np.sum(alarm[y_true == 0]))
    n_true  = int(np.sum(alarm[y_true == 1]))
    n_total = int(np.sum(alarm))

    # Durasi interictal dalam jam
    n_interictal_segs = int(np.sum(y_true == 0))
    interictal_hours  = (n_interictal_segs * seg_dur_s) / 3600.0
    far = n_false / interictal_hours if interictal_hours > 0 else float('nan')

    # Detection latency
    onset_indices = np.where(y_true == 1)[0]
    alarm_indices = np.where(alarm  == 1)[0]

    onset_idx        = int(onset_indices[0]) if len(onset_indices) > 0 else None
    first_alarm_idx  = None
    latency_s        = None

    if onset_idx is not None and len(alarm_indices) > 0:
        # Cari alarm pertama yang terpicu SETELAH onset seizure
        post_onset_alarms = alarm_indices[alarm_indices >= onset_idx]
        if len(post_onset_alarms) > 0:
            first_alarm_idx = int(post_onset_alarms[0])
            latency_s = (first_alarm_idx - onset_idx) * seg_dur_s

    return {
        'n_alarms_total':       n_total,
        'n_false_alarms':       n_false,
        'n_true_alarms':        n_true,
        'interictal_hours':     round(interictal_hours, 4),
        'false_alarm_rate':     round(far, 4),       # per jam
        'onset_idx':            onset_idx,
        'first_alarm_idx':      first_alarm_idx,
        'detection_latency_s':  latency_s,
    }


# ─── Plot alarm satu sesi ────────────────────────────────────

def plot_alarm_session(y_true, y_pred, alarm, patient_id, session_id,
                       metrics, seg_dur_s=SEG_DURATION, out_dir=ALARM_DIR):
    t = np.arange(len(y_true)) * seg_dur_s

    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    fig.suptitle(
        f'Alarm Sistem — {patient_id} / {session_id}\n'
        f'FAR = {metrics["false_alarm_rate"]:.2f}/jam  |  '
        f'Latency = {metrics["detection_latency_s"]} s  |  '
        f'Consec window = {CONSEC_WINDOW} segmen',
        fontsize=11, fontweight='bold'
    )

    # Baris 1: Ground Truth
    axes[0].fill_between(t, y_true, alpha=0.6, color='#1565C0', step='post')
    axes[0].set_ylabel('Label\n(GT)', fontsize=9)
    axes[0].set_ylim(-0.1, 1.3)
    axes[0].set_yticks([0, 1])
    axes[0].set_yticklabels(['Interictal', 'Preictal'], fontsize=8)
    axes[0].spines[['top', 'right']].set_visible(False)

    # Baris 2: Prediksi model
    axes[1].fill_between(t, y_pred, alpha=0.6, color='#E65100', step='post')
    axes[1].set_ylabel('Prediksi\nModel', fontsize=9)
    axes[1].set_ylim(-0.1, 1.3)
    axes[1].set_yticks([0, 1])
    axes[1].set_yticklabels(['0', '1'], fontsize=8)
    axes[1].spines[['top', 'right']].set_visible(False)

    # Baris 3: Alarm output
    alarm_t = t[alarm == 1]
    axes[2].vlines(alarm_t, 0, 1, color='#B71C1C', lw=1.2, alpha=0.8)
    if metrics['onset_idx'] is not None:
        axes[2].axvline(metrics['onset_idx'] * seg_dur_s,
                        color='#1B5E20', lw=2, ls='--', label='Onset GT')
    if metrics['first_alarm_idx'] is not None:
        axes[2].axvline(metrics['first_alarm_idx'] * seg_dur_s,
                        color='#B71C1C', lw=2, ls='--', label='Alarm pertama')
    axes[2].set_ylabel('Alarm\nOutput', fontsize=9)
    axes[2].set_ylim(-0.1, 1.3)
    axes[2].set_yticks([0, 1])
    axes[2].set_yticklabels(['OFF', 'ON'], fontsize=8)
    axes[2].set_xlabel('Waktu (detik)', fontsize=9)
    axes[2].legend(fontsize=8, loc='upper right')
    axes[2].spines[['top', 'right']].set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = out_dir / f'{patient_id}_{session_id}_alarm.png'
    fig.savefig(str(out_path), dpi=120, bbox_inches='tight')
    plt.close(fig)
    return out_path


# ─── Muat model terbaik ──────────────────────────────────────

def load_best_model(model_dir: Path, results_csv: Path):
    """
    Load model dengan ROC-AUC tertinggi dari model_results.csv.
    Fallback ke Random Forest jika CSV tidak ada.
    """
    if results_csv.exists():
        df_res = pd.read_csv(results_csv)
        best_name = df_res.sort_values('roc_auc', ascending=False).iloc[0]['model']
        model_path = model_dir / f'{best_name.replace(" ", "_")}.pkl'
        if model_path.exists():
            print(f'  Model terbaik: {best_name} ({model_path.name})')
            return joblib.load(model_path), best_name

    # Fallback
    fallback = model_dir / 'Random_Forest.pkl'
    if fallback.exists():
        print('  Model fallback: Random Forest')
        return joblib.load(fallback), 'Random Forest'

    return None, None


# ─── Main ────────────────────────────────────────────────────

def main():
    print('=' * 60)
    print('  Script 6 — Simulasi Sistem Alarm Kejang Dini')
    print('=' * 60)

    proc_pkl = OUTPUT_DIR / 'features_processed.pkl'
    if not proc_pkl.exists():
        print(f'  ERROR: {proc_pkl} tidak ditemukan.')
        print('  Jalankan Script 4 & 5 terlebih dahulu.')
        return

    with open(proc_pkl, 'rb') as f:
        bundle = pickle.load(f)

    X_test       = bundle['X_test']
    y_test       = bundle['y_test']
    df_test_meta = bundle.get('df_test_meta', None)

    # Muat model
    model, model_name = load_best_model(
        MODEL_DIR, OUTPUT_DIR / 'model_results.csv'
    )
    if model is None:
        print('  ERROR: Tidak ada model tersimpan.')
        print('  Jalankan Script 5 terlebih dahulu.')
        return

    # Prediksi seluruh test set
    y_pred_all = model.predict(X_test)

    alarm_records = []

    if df_test_meta is not None and len(df_test_meta) == len(y_pred_all):
        # Proses per pasien-sesi agar alarm time-series bermakna
        df_test_meta = df_test_meta.reset_index(drop=True)
        df_test_meta['y_true'] = y_test
        df_test_meta['y_pred'] = y_pred_all

        groups = df_test_meta.groupby(['patient_id', 'session_id'])

        for (pid, sid), grp in groups:
            grp_sorted = grp.sort_values('seg_global').reset_index(drop=True)
            yt   = grp_sorted['y_true'].values
            yp   = grp_sorted['y_pred'].values
            alrm = compute_alarm_signal(yp, CONSEC_WINDOW)

            met  = compute_alarm_metrics(yt, alrm)
            print(f'\n  {pid}/{sid}:')
            print(f'    Segmen         : {len(yt)}')
            print(f'    Alarm terpicu  : {met["n_alarms_total"]} '
                  f'(TP={met["n_true_alarms"]}, FP={met["n_false_alarms"]})')
            print(f'    FAR            : {met["false_alarm_rate"]:.3f} /jam')
            print(f'    Latency        : {met["detection_latency_s"]} detik')

            plot_path = plot_alarm_session(yt, yp, alrm, pid, sid, met)
            print(f'    Plot           : {plot_path.name}')

            alarm_records.append({
                'patient_id':      pid,
                'session_id':      sid,
                'model':           model_name,
                'n_segments':      len(yt),
                **met,
            })

    else:
        # Fallback: proses sebagai satu sekuens panjang
        print('  Metadata tidak tersedia, proses sebagai sekuens tunggal.')
        alrm = compute_alarm_signal(y_pred_all, CONSEC_WINDOW)
        met  = compute_alarm_metrics(y_test, alrm)
        print(f'\n  GLOBAL:')
        print(f'    Alarm terpicu : {met["n_alarms_total"]}')
        print(f'    FAR           : {met["false_alarm_rate"]:.3f} /jam')
        print(f'    Latency       : {met["detection_latency_s"]} detik')
        alarm_records.append({'patient_id': 'ALL', 'session_id': 'ALL',
                               'model': model_name, **met})

    # ── Rangkuman ────────────────────────────────────────────
    df_alarm = pd.DataFrame(alarm_records)
    csv_path = OUTPUT_DIR / 'alarm_results.csv'
    df_alarm.to_csv(csv_path, index=False)

    print('\n')
    print('=' * 70)
    print('  RANGKUMAN SISTEM ALARM')
    print('=' * 70)
    numeric_cols = ['n_alarms_total', 'n_false_alarms', 'n_true_alarms',
                    'false_alarm_rate', 'detection_latency_s']
    existing_cols = [c for c in numeric_cols if c in df_alarm.columns]
    if not df_alarm.empty and existing_cols:
        print(df_alarm[['patient_id', 'session_id'] + existing_cols].to_string(
            index=False))
        print()
        print(f'  Rata-rata FAR     : '
              f'{df_alarm["false_alarm_rate"].mean():.3f} /jam')
        latencies = df_alarm['detection_latency_s'].dropna()
        if len(latencies) > 0:
            print(f'  Rata-rata Latency : {latencies.mean():.1f} detik')
    print('=' * 70)
    print(f'\n  Hasil disimpan: {csv_path}')
    print(f'  Plot disimpan : {ALARM_DIR}')
    print('=' * 60)


if __name__ == '__main__':
    main()