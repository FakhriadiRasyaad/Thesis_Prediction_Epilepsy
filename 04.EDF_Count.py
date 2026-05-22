from pathlib import Path
from collections import Counter

INPUT_DIR = Path(r"D:\TUSZ_OUTPUT\Pemisah_EDF")

edf_files = list(INPUT_DIR.rglob("*.edf"))
print(f"Total file EDF (rekursif): {len(edf_files)}")

# hitung per subfolder level-1 (langsung di bawah INPUT_DIR)
counts = Counter()
for p in edf_files:
    rel = p.relative_to(INPUT_DIR)
    top_folder = rel.parts[0] if len(rel.parts) > 1 else "(root)"
    counts[top_folder] += 1

print("\nJumlah EDF per subfolder (level-1):")
total_sum = 0
for folder, cnt in counts.most_common():
    print(f"{folder}: {cnt}")
    total_sum += cnt

print(f"\nTOTAL (penjumlahan semua subfolder): {total_sum}")