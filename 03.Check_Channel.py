from pathlib import Path
from collections import Counter, defaultdict
import pandas as pd
import re

# =========================
# CONFIG
# =========================
INPUT_DIR = Path(r"D:\TUSZ_OUTPUT\Pemisah_EDF")
OUT_DIR = INPUT_DIR / "_montage_from_csv_stats"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Mapping opsional T3/T4/T5/T6 -> T7/T8/P7/P8
ELECTRODE_MAP = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}

def norm_electrode(x: str, use_1020_mapping=True) -> str:
    s = x.strip().upper()
    s = re.sub(r"[^A-Z0-9]", "", s)
    if use_1020_mapping and s in ELECTRODE_MAP:
        s = ELECTRODE_MAP[s]
    return s

def normalize_pair(pair_name: str, use_1020_mapping=True) -> str:
    s = pair_name.strip().upper().replace(" ", "")
    if "-" not in s:
        return s
    a, b = s.split("-", 1)
    a = norm_electrode(a, use_1020_mapping)
    b = norm_electrode(b, use_1020_mapping)
    return f"{a}-{b}"

def safe_float(x):
    try:
        return float(x)
    except:
        return None

def main(use_1020_mapping=False, count_only_label=None):
    """
    use_1020_mapping:
      - False: biarkan T3/T4/T5/T6 apa adanya (sesuai filemu)
      - True : normalisasi ke T7/T8/P7/P8

    count_only_label:
      - None : hitung semua label (bckg + gnsz + dll)
      - "gnsz": hanya hitung segmen dengan label gnsz
      - "bckg": hanya background, dst
    """
    csv_files = sorted(INPUT_DIR.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"Tidak ada .csv ditemukan di: {INPUT_DIR}")

    # --- METRIK ---
    # 1) presence per file (montage ada / tidak) => max 35
    presence_counter = Counter()

    # 2) total segmen (jumlah baris)
    segment_counter = Counter()

    # 3) total durasi (sum end-start)
    duration_sum = defaultdict(float)

    # opsional: durasi per label
    duration_by_label = defaultdict(lambda: defaultdict(float))

    per_file_rows = []
    total_files = 0

    for idx, csv_path in enumerate(csv_files, start=1):
        try:
            total_files += 1
            pairs_in_this_file = set()

            with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
                for line_no, line in enumerate(f, start=1):
                    line = line.strip()
                    if not line:
                        continue

                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) < 5:
                        # skip baris rusak / header aneh
                        continue

                    pair_raw, start_s, end_s, label, prob_s = parts[:5]
                    label = label.strip().lower()

                    if count_only_label is not None and label != count_only_label.lower():
                        continue

                    pair = normalize_pair(pair_raw, use_1020_mapping=use_1020_mapping)

                    start = safe_float(start_s)
                    end = safe_float(end_s)
                    if start is None or end is None:
                        continue

                    dur = max(0.0, end - start)

                    pairs_in_this_file.add(pair)
                    segment_counter[pair] += 1
                    duration_sum[pair] += dur
                    duration_by_label[pair][label] += dur

            # presence update
            presence_counter.update(pairs_in_this_file)

            per_file_rows.append({
                "index": idx,
                "csv_path": str(csv_path),
                "n_unique_pairs": len(pairs_in_this_file),
                "pairs_unique": ", ".join(sorted(pairs_in_this_file)),
            })

            print(f"[{idx}/{len(csv_files)}] OK {csv_path.name} | unique_pairs={len(pairs_in_this_file)}")

        except Exception as e:
            print(f"[{idx}/{len(csv_files)}] FAIL {csv_path} -> {e}")
            per_file_rows.append({"index": idx, "csv_path": str(csv_path), "error": str(e)})

    # =========================
    # OUTPUT TABLES
    # =========================
    all_pairs = sorted(set(presence_counter.keys()) | set(segment_counter.keys()) | set(duration_sum.keys()))

    rows = []
    for p in all_pairs:
        rows.append({
            "montage_pair": p,
            "file_count": presence_counter.get(p, 0),              # max 35
            "pct_files": round(presence_counter.get(p, 0) / total_files * 100, 2) if total_files else 0.0,
            "segment_count": segment_counter.get(p, 0),
            "total_duration_sec": round(duration_sum.get(p, 0.0), 4),
        })

    summary_df = pd.DataFrame(rows).sort_values(
        by=["file_count", "segment_count", "total_duration_sec"],
        ascending=[False, False, False]
    )

    # durasi per label jadi kolom tambahan
    # contoh kolom: dur_gnsz, dur_bckg, dll
    label_set = set()
    for p in duration_by_label:
        label_set |= set(duration_by_label[p].keys())
    for lab in sorted(label_set):
        summary_df[f"dur_{lab}_sec"] = summary_df["montage_pair"].apply(
            lambda x: round(duration_by_label[x].get(lab, 0.0), 4)
        )

    out_summary = OUT_DIR / "montage_summary.csv"
    out_perfile = OUT_DIR / "per_file_pairs.csv"

    summary_df.to_csv(out_summary, index=False, encoding="utf-8-sig")
    pd.DataFrame(per_file_rows).to_csv(out_perfile, index=False, encoding="utf-8-sig")

    print("\n=== TOP 30 (by file_count -> segment_count -> duration) ===")
    print(summary_df.head(30).to_string(index=False))

    print(f"\nSaved:\n- {out_summary}\n- {out_perfile}")
    print(f"Total CSV files diproses: {total_files}")
    if count_only_label:
        print(f"Filter label aktif: {count_only_label}")

if __name__ == "__main__":
    # sesuai contoh datamu: biarkan T3/T4/T5/T6, jadi False
    # kalau kamu mau mapping ke T7/T8/P7/P8: ubah ke True
    main(use_1020_mapping=False, count_only_label=None)