from pathlib import Path
from collections import Counter, defaultdict
import pandas as pd
import re

# ==========================================================
# CONFIGURATION
# ==========================================================
INPUT_DIR = Path(r"D:\TUSZ_OUTPUT\Pemisah_EDF")
OUT_DIR = INPUT_DIR / "_channel_stats"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Optional mapping old EEG names to 10-20 system
ELECTRODE_MAP = {
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8"
}


# ==========================================================
# Normalize electrode name
# Example:
#   fp1 -> FP1
#   t3  -> T3
# ==========================================================
def norm_electrode(x, use_1020_mapping=True):

    s = x.strip().upper()
    s = re.sub(r"[^A-Z0-9]", "", s)

    if use_1020_mapping and s in ELECTRODE_MAP:
        s = ELECTRODE_MAP[s]

    return s


# ==========================================================
# Split montage pair into two channels
#
# Example:
#   FP1-F7
#
# becomes
#
#   FP1
#   F7
# ==========================================================
def normalize_pair(pair_name, use_1020_mapping=True):

    s = pair_name.strip().upper().replace(" ", "")

    if "-" not in s:
        return s

    a, b = s.split("-", 1)

    a = norm_electrode(a, use_1020_mapping)
    b = norm_electrode(b, use_1020_mapping)

    return a, b


def safe_float(x):

    try:
        return float(x)
    except:
        return None


# ==========================================================
# MAIN PROGRAM
# ==========================================================
def main(use_1020_mapping=False,
         count_only_label=None):

    csv_files = sorted(INPUT_DIR.rglob("*.csv"))

    if len(csv_files) == 0:
        raise FileNotFoundError("CSV files not found.")

    # ======================================================
    # Counter declarations
    # ======================================================

    # Number of files containing a channel
    file_counter = Counter()

    # Total number of channel appearances
    segment_counter = Counter()

    # Total duration for every channel
    duration_counter = defaultdict(float)

    # Duration grouped by label
    duration_by_label = defaultdict(lambda: defaultdict(float))

    total_files = 0
    per_file_rows = []

    # ======================================================
    # LOOP OVER EVERY CSV
    # ======================================================
    for idx, csv_path in enumerate(csv_files, start=1):

        total_files += 1

        # Channel set used only for this file
        channels_this_file = set()

        try:

            with open(csv_path,
                      "r",
                      encoding="utf-8",
                      errors="ignore") as f:

                for line in f:

                    line = line.strip()

                    if line == "":
                        continue

                    parts = [p.strip() for p in line.split(",")]

                    if len(parts) < 5:
                        continue

                    pair_raw, start_s, end_s, label, prob = parts[:5]

                    label = label.lower()

                    # Optional label filter
                    if count_only_label is not None:
                        if label != count_only_label.lower():
                            continue

                    start = safe_float(start_s)
                    end = safe_float(end_s)

                    if start is None or end is None:
                        continue

                    duration = max(0.0, end - start)

                    # ==========================================
                    # CONVERT MONTAGE INTO CHANNELS
                    #
                    # Example
                    #
                    # FP1-F7
                    #
                    # becomes
                    #
                    # FP1
                    # F7
                    # ==========================================
                    result = normalize_pair(
                        pair_raw,
                        use_1020_mapping
                    )

                    if isinstance(result, tuple):
                        channels = list(result)
                    else:
                        channels = [result]

                    # ==========================================
                    # ************* MAIN COUNTING **************
                    #
                    # THIS IS THE MOST IMPORTANT PART
                    #
                    # Every individual EEG channel is counted.
                    #
                    # Example:
                    #
                    # FP1-F7
                    #
                    # ->
                    #
                    # FP1 += 1
                    # F7  += 1
                    #
                    # Next montage:
                    #
                    # F7-T3
                    #
                    # ->
                    #
                    # F7 += 1
                    # T3 += 1
                    #
                    # At the end we know
                    # how many times each channel appears
                    # across the whole dataset.
                    # ==========================================
                    for ch in channels:

                        # remember channel exists in this file
                        channels_this_file.add(ch)

                        # total appearances
                        segment_counter[ch] += 1

                        # total duration
                        duration_counter[ch] += duration

                        # duration by label
                        duration_by_label[ch][label] += duration

            # ==========================================
            # Count how many files contain this channel
            #
            # Example:
            #
            # File1 has FP1
            # File2 has FP1
            # File3 does not
            #
            # file_counter[FP1] = 2
            # ==========================================
            file_counter.update(channels_this_file)

            per_file_rows.append({

                "index": idx,

                "csv": csv_path.name,

                "unique_channels":
                    len(channels_this_file),

                "channels":
                    ", ".join(
                        sorted(channels_this_file)
                    )
            })

            print(
                f"[{idx}/{len(csv_files)}] "
                f"{csv_path.name} "
                f"({len(channels_this_file)} channels)"
            )

        except Exception as e:

            print(csv_path, e)

    # ======================================================
    # BUILD SUMMARY TABLE
    # ======================================================
    all_channels = sorted(file_counter.keys())

    rows = []

    for ch in all_channels:

        row = {

            "channel": ch,

            "file_count":
                file_counter[ch],

            "pct_files":
                round(
                    file_counter[ch] /
                    total_files * 100,
                    2
                ),

            "segment_count":
                segment_counter[ch],

            "total_duration_sec":
                round(duration_counter[ch], 2)

        }

        labels = duration_by_label[ch]

        for lab in sorted(labels.keys()):

            row[f"dur_{lab}_sec"] = round(
                labels[lab],
                2
            )

        rows.append(row)

    summary = pd.DataFrame(rows)

    summary = summary.sort_values(

        by=[
            "file_count",
            "segment_count",
            "total_duration_sec"
        ],

        ascending=False

    )

    # ======================================================
    # SAVE CSV
    # ======================================================
    summary.to_csv(

        OUT_DIR / "channel_summary.csv",

        index=False,

        encoding="utf-8-sig"

    )

    pd.DataFrame(per_file_rows).to_csv(

        OUT_DIR / "per_file_channels.csv",

        index=False,

        encoding="utf-8-sig"

    )

    # ======================================================
    # SHOW RESULT
    # ======================================================
    print("\n==============================")
    print("TOP EEG CHANNELS")
    print("==============================")

    print(summary.head(100).to_string(index=False))

    print("\nSaved to")

    print(OUT_DIR)


# ==========================================================
# RUN PROGRAM
# ==========================================================
if __name__ == "__main__":

    main(

        use_1020_mapping=False,

        count_only_label=None

    )
