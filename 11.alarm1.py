#!/usr/bin/env python3
"""
Script 6 — Simulasi Sistem Alarm Kejang Dini (ML + DL)
=======================================================
Input  : pipeline_output/features_processed.pkl  (dari Script 4)
         pipeline_output/models/                  (dari Script 5)
         pipeline_output/model_results.csv

Logika Alarm:
  alarm[t] = 1  iff  all(pred[t-12 : t]) == 1
  → Alarm terpicu jika 12 prediksi berturut-turut = positif (preictal)

Metrik khusus:
  False Alarm Rate   : jumlah alarm di segmen label 0 / per jam
  Detection Latency  : waktu (detik) dari onset label 1 pertama
                       hingga alarm pertama terpicu

Proses:
  1. Load semua model (ML .pkl + DL .pt)
  2. Prediksi test set per pasien-sesi
  3. Jalankan logika alarm per model
  4. Hitung FAR + latency
  5. Simpan hasil + plot per model

Output : pipeline_output/alarm_results.csv
         pipeline_output/alarm_plots/  — PNG per pasien-sesi per model
         pipeline_output/alarm_summary.png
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

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# ─── Konfigurasi ─────────────────────────────────────────────
BASE_DIR    = Path(r'D:\TUSZ_OUTPUT\Pemisah_EDF')
OUTPUT_DIR  = BASE_DIR / 'pipeline_output'
MODEL_DIR   = OUTPUT_DIR / 'models'
ALARM_DIR   = OUTPUT_DIR / 'alarm_plots'
ALARM_DIR.mkdir(parents=True, exist_ok=True)

SEG_DURATION  = 5.0    # detik per segmen
CONSEC_WINDOW = 12     # berapa prediksi positif berturut-turut untuk trigger alarm


# ═══════════════════════════════════════════════════════════════
#  LOGIKA ALARM
# ═══════════════════════════════════════════════════════════════

def compute_alarm_signal(predictions: np.ndarray,
                         consec: int = CONSEC_WINDOW) -> np.ndarray:
    """
    alarm[t] = 1  iff  all(predictions[t-consec : t]) == 1
    Membutuhkan minimal `consec` index sebelumnya.
    """
    predictions = np.asarray(predictions, dtype=int)
    N     = len(predictions)
    alarm = np.zeros(N, dtype=int)
    for t in range(consec, N):
        if np.all(predictions[t - consec: t] == 1):
            alarm[t] = 1
    return alarm


def compute_alarm_metrics(y_true: np.ndarray, alarm: np.ndarray,
                           seg_dur_s: float = SEG_DURATION) -> dict:
    """
    Hitung False Alarm Rate (per jam) dan Detection Latency (detik).
    """
    y_true = np.asarray(y_true, dtype=int)
    alarm  = np.asarray(alarm,  dtype=int)

    n_false = int(np.sum(alarm[y_true == 0]))
    n_true  = int(np.sum(alarm[y_true == 1]))
    n_total = int(np.sum(alarm))

    # Durasi interictal dalam jam
    n_inter_segs = int(np.sum(y_true == 0))
    inter_hours  = (n_inter_segs * seg_dur_s) / 3600.0
    far = n_false / inter_hours if inter_hours > 0 else float('nan')

    # Detection latency
    onset_indices = np.where(y_true == 1)[0]
    alarm_indices = np.where(alarm  == 1)[0]

    onset_idx       = int(onset_indices[0]) if len(onset_indices) > 0 else None
    first_alarm_idx = None
    latency_s       = None

    if onset_idx is not None and len(alarm_indices) > 0:
        post_onset = alarm_indices[alarm_indices >= onset_idx]
        if len(post_onset) > 0:
            first_alarm_idx = int(post_onset[0])
            latency_s       = round((first_alarm_idx - onset_idx) * seg_dur_s, 1)

    return {
        'n_alarms_total':      n_total,
        'n_false_alarms':      n_false,
        'n_true_alarms':       n_true,
        'interictal_hours':    round(inter_hours, 4),
        'false_alarm_rate':    round(far, 4) if not np.isnan(far) else float('nan'),
        'onset_idx':           onset_idx,
        'first_alarm_idx':     first_alarm_idx,
        'detection_latency_s': latency_s,
    }


# ═══════════════════════════════════════════════════════════════
#  LOAD MODELS
# ═══════════════════════════════════════════════════════════════

def load_all_models(model_dir: Path, n_feat: int) -> dict:
    """
    Load semua model ML (.pkl) dan DL (.pt) dari model_dir.
    Kembalikan dict {model_name: predict_fn}
    dimana predict_fn(X) → (y_pred, y_prob)
    """
    models = {}

    # ── ML models (.pkl, bukan *_config.pkl) ────────────────
    for pkl_path in sorted(model_dir.glob('*.pkl')):
        if pkl_path.name.endswith('_config.pkl'):
            continue
        try:
            clf  = joblib.load(pkl_path)
            name = pkl_path.stem.replace('_', ' ')

            def make_ml_fn(m):
                def predict_fn(X):
                    yp = m.predict(X)
                    yb = None
                    if hasattr(m, 'predict_proba'):
                        yb = m.predict_proba(X)[:, 1]
                    elif hasattr(m, 'decision_function'):
                        raw = m.decision_function(X)
                        yb  = (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)
                    return yp, yb
                return predict_fn

            models[name] = make_ml_fn(clf)
            print(f'    ML loaded  : {name}')
        except Exception as e:
            print(f'    WARN skip  : {pkl_path.name} ({e})')

    # ── DL models (.pt) ──────────────────────────────────────
    if TORCH_AVAILABLE:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        for pt_path in sorted(model_dir.glob('*.pt')):
            name        = pt_path.stem.replace('_', '-')
            config_path = model_dir / f'{pt_path.stem}_config.pkl'
            if not config_path.exists():
                print(f'    WARN skip  : {pt_path.name} (config tidak ada)')
                continue
            try:
                config      = joblib.load(config_path)
                model_cls   = config['model_cls']
                model_kw    = config['kwargs']
                # Override n_feat sesuai data aktual
                model_kw['n_feat'] = n_feat

                net = model_cls(**model_kw).to(device)
                net.load_state_dict(
                    torch.load(pt_path, map_location=device))
                net.eval()

                def make_dl_fn(m, dev):
                    def predict_fn(X):
                        with torch.no_grad():
                            xt     = torch.FloatTensor(X).to(dev)
                            logits = m(xt)
                            probs  = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
                            preds  = logits.argmax(dim=1).cpu().numpy()
                        return preds, probs
                    return predict_fn

                models[name] = make_dl_fn(net, device)
                print(f'    DL loaded  : {name}')
            except Exception as e:
                print(f'    WARN skip  : {pt_path.name} ({e})')

    return models


# ═══════════════════════════════════════════════════════════════
#  PLOT
# ═══════════════════════════════════════════════════════════════

def plot_alarm_session(y_true, y_pred, alarm, patient_id, session_id,
                       model_name, metrics, seg_dur_s=SEG_DURATION,
                       out_dir=ALARM_DIR):
    t   = np.arange(len(y_true)) * seg_dur_s
    far = metrics['false_alarm_rate']
    lat = metrics['detection_latency_s']

    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    fig.suptitle(
        f'{model_name}  |  {patient_id} / {session_id}\n'
        f'FAR = {far:.2f}/jam  |  '
        f'Latency = {lat} s  |  '
        f'Consec window = {CONSEC_WINDOW} segmen',
        fontsize=10, fontweight='bold',
    )

    # Baris 1 — Ground Truth
    axes[0].fill_between(t, y_true, step='post', alpha=0.6, color='#1565C0')
    axes[0].set_ylabel('Label (GT)', fontsize=8)
    axes[0].set_ylim(-0.15, 1.4)
    axes[0].set_yticks([0, 1])
    axes[0].set_yticklabels(['Inter (0)', 'Preictal (1)'], fontsize=7)
    axes[0].spines[['top', 'right']].set_visible(False)

    # Baris 2 — Prediksi
    axes[1].fill_between(t, y_pred, step='post', alpha=0.6, color='#E65100')
    axes[1].set_ylabel('Prediksi', fontsize=8)
    axes[1].set_ylim(-0.15, 1.4)
    axes[1].set_yticks([0, 1])
    axes[1].set_yticklabels(['0', '1'], fontsize=7)
    axes[1].spines[['top', 'right']].set_visible(False)

    # Baris 3 — Alarm
    alarm_t = t[alarm == 1]
    axes[2].vlines(alarm_t, 0, 1, color='#B71C1C', lw=1.0, alpha=0.7)

    onset_idx = metrics.get('onset_idx')
    if onset_idx is not None:
        axes[2].axvline(onset_idx * seg_dur_s, color='#1B5E20',
                        lw=2, ls='--', label=f'Onset GT')
    first_alarm_idx = metrics.get('first_alarm_idx')
    if first_alarm_idx is not None:
        axes[2].axvline(first_alarm_idx * seg_dur_s, color='#B71C1C',
                        lw=2, ls='--', label='Alarm pertama')

    axes[2].set_ylabel('Alarm', fontsize=8)
    axes[2].set_ylim(-0.15, 1.4)
    axes[2].set_yticks([0, 1])
    axes[2].set_yticklabels(['OFF', 'ON'], fontsize=7)
    axes[2].set_xlabel('Waktu (detik)', fontsize=9)
    axes[2].legend(fontsize=8, loc='upper right')
    axes[2].spines[['top', 'right']].set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    safe_model = model_name.replace(' ', '_').replace('-', '')
    out_path   = out_dir / f'{patient_id}_{session_id}_{safe_model}_alarm.png'
    fig.savefig(str(out_path), dpi=110, bbox_inches='tight')
    plt.close(fig)
    return out_path


def save_alarm_summary_chart(df_alarm: pd.DataFrame, out_dir: Path):
    """
    Heatmap / grouped bar FAR dan latency per model.
    """
    if df_alarm.empty:
        return

    df_grp = (df_alarm.groupby('model')
              .agg(avg_far=('false_alarm_rate', 'mean'),
                   avg_latency=('detection_latency_s', 'mean'))
              .sort_values('avg_far')
              .reset_index())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # FAR
    clrs = ['#B71C1C' if n in {'CNN-1D','LSTM','ResNet-1D'} else '#1565C0'
            for n in df_grp['model']]
    axes[0].barh(df_grp['model'], df_grp['avg_far'],
                 color=clrs, alpha=0.82)
    axes[0].set_xlabel('False Alarm Rate (per jam)', fontsize=9)
    axes[0].set_title('Rata-rata FAR per Model', fontweight='bold')
    axes[0].spines[['top', 'right']].set_visible(False)
    for i, v in enumerate(df_grp['avg_far']):
        if not np.isnan(v):
            axes[0].text(v + 0.01, i, f'{v:.2f}', va='center', fontsize=8)

    # Latency
    lat_vals = df_grp['avg_latency'].fillna(0)
    axes[1].barh(df_grp['model'], lat_vals, color=clrs, alpha=0.82)
    axes[1].set_xlabel('Detection Latency rata-rata (detik)', fontsize=9)
    axes[1].set_title('Rata-rata Detection Latency per Model', fontweight='bold')
    axes[1].spines[['top', 'right']].set_visible(False)
    for i, v in enumerate(lat_vals):
        axes[1].text(v + 1, i, f'{v:.1f}s', va='center', fontsize=8)

    fig.suptitle('Sistem Alarm — Perbandingan Antar Model\n'
                 '(Biru=ML, Merah=DL)',
                 fontsize=11, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / 'alarm_summary.png', dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'  Summary chart   : alarm_summary.png')


# ═══════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    print('=' * 65)
    print('  Script 6 — Sistem Alarm Kejang Dini (ML + DL)')
    print('=' * 65)
    print(f'  Consecutive window : {CONSEC_WINDOW} segmen '
          f'({CONSEC_WINDOW * SEG_DURATION:.0f} detik)')

    proc_pkl = OUTPUT_DIR / 'features_processed.pkl'
    if not proc_pkl.exists():
        print(f'  ERROR: {proc_pkl} tidak ditemukan.')
        return

    with open(proc_pkl, 'rb') as f:
        bundle = pickle.load(f)

    X_test       = bundle['X_test']
    y_test       = bundle['y_test']
    df_test_meta = bundle.get('df_test_meta', pd.DataFrame())

    n_feat = X_test.shape[1]
    print(f'  X_test shape : {X_test.shape}')
    print(f'\n  Loading models dari {MODEL_DIR}...')

    models = load_all_models(MODEL_DIR, n_feat)
    if not models:
        print('  ERROR: Tidak ada model ditemukan.')
        return
    print(f'\n  Total model loaded : {len(models)}')

    alarm_records = []

    for model_name, predict_fn in models.items():
        print(f'\n  {"─"*55}')
        print(f'  Model: {model_name}')
        print(f'  {"─"*55}')

        try:
            y_pred_all, y_prob_all = predict_fn(X_test)
        except Exception as e:
            print(f'  ERROR prediksi: {e}')
            continue

        if (not df_test_meta.empty
                and len(df_test_meta) == len(y_pred_all)):

            df_meta = df_test_meta.reset_index(drop=True).copy()
            df_meta['y_true'] = y_test
            df_meta['y_pred'] = y_pred_all
            if y_prob_all is not None:
                df_meta['y_prob'] = y_prob_all

            groups = df_meta.groupby(['patient_id', 'session_id'])

            for (pid, sid), grp in groups:
                grp_s = grp.sort_values('seg_global').reset_index(drop=True)
                yt    = grp_s['y_true'].values
                yp    = grp_s['y_pred'].values
                alrm  = compute_alarm_signal(yp, CONSEC_WINDOW)
                met   = compute_alarm_metrics(yt, alrm)

                print(f'  {pid}/{sid}:')
                print(f'    Alarm terpicu : {met["n_alarms_total"]} '
                      f'(TP={met["n_true_alarms"]}, FP={met["n_false_alarms"]})')
                print(f'    FAR           : '
                      f'{met["false_alarm_rate"]:.3f} /jam')
                print(f'    Latency       : {met["detection_latency_s"]} detik')

                # Simpan plot hanya untuk sesi yang punya ictal
                has_ictal = grp_s.get('has_ictal', pd.Series([0])).max()
                if has_ictal:
                    plot_alarm_session(yt, yp, alrm, pid, sid,
                                       model_name, met)

                alarm_records.append({
                    'model':       model_name,
                    'patient_id':  pid,
                    'session_id':  sid,
                    'n_segments':  len(yt),
                    **met,
                })

        else:
            # Fallback: proses sebagai satu sekuens
            print('  Metadata tidak tersedia — proses sebagai sekuens tunggal.')
            alrm = compute_alarm_signal(y_pred_all, CONSEC_WINDOW)
            met  = compute_alarm_metrics(y_test, alrm)
            print(f'  FAR     : {met["false_alarm_rate"]:.3f} /jam')
            print(f'  Latency : {met["detection_latency_s"]} detik')
            alarm_records.append({
                'model': model_name, 'patient_id': 'ALL',
                'session_id': 'ALL', **met,
            })

    # ── Rangkuman ────────────────────────────────────────────
    if not alarm_records:
        print('\n  Tidak ada hasil alarm.')
        return

    df_alarm = pd.DataFrame(alarm_records)
    csv_path = OUTPUT_DIR / 'alarm_results.csv'
    df_alarm.to_csv(csv_path, index=False)

    # Tabel rata-rata per model
    agg_cols = ['false_alarm_rate', 'detection_latency_s',
                 'n_alarms_total', 'n_false_alarms', 'n_true_alarms']
    agg_cols = [c for c in agg_cols if c in df_alarm.columns]
    df_agg   = (df_alarm.groupby('model')[agg_cols]
                .mean()
                .sort_values('false_alarm_rate')
                .round(3)
                .reset_index())

    print('\n')
    print('=' * 72)
    print('  RANGKUMAN SISTEM ALARM — rata-rata per model')
    print('=' * 72)
    print(df_agg.to_string(index=False))
    print('=' * 72)

    save_alarm_summary_chart(df_alarm, OUTPUT_DIR)

    print(f'\n  Hasil disimpan  : {csv_path}')
    print(f'  Plot disimpan   : {ALARM_DIR}')
    print('=' * 65)


if __name__ == '__main__':
    main()