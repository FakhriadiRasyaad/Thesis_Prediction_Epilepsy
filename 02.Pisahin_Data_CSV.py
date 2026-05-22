import os
import shutil
from pathlib import Path
import logging

def separate_edf_files(input_folder, output_folder):
    """
    Memisahkan file EDF dan CSV dari folder.
    Jika folder hanya berisi 1 file EDF, file tersebut tidak di-copy.
    Jika folder berisi lebih dari 1 file EDF, semua EDF dan CSV terkait di-copy ke output folder.
    """
    
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    # Iterasi setiap subfolder di input_folder
    for folder_name in os.listdir(input_folder):
        folder_path = os.path.join(input_folder, folder_name)
        
        if not os.path.isdir(folder_path):
            continue
        
        # Hitung jumlah file EDF
        edf_files = [f for f in os.listdir(folder_path) if f.endswith('.edf')]
        
        # Jika lebih dari 1 file EDF, copy ke output folder
        if len(edf_files) > 1:
            output_subfolder = os.path.join(output_folder, folder_name)
            if not os.path.exists(output_subfolder):
                os.makedirs(output_subfolder)
            
            for edf_file in edf_files:
                src = os.path.join(folder_path, edf_file)
                dst = os.path.join(output_subfolder, edf_file)
                shutil.copy2(src, dst)
                print(f"Copied: {edf_file} to {output_subfolder}")
                
                # Copy corresponding CSV file if exists
                csv_file = edf_file.replace('.edf', '.csv')
                csv_src = os.path.join(folder_path, csv_file)
                if os.path.exists(csv_src):
                    csv_dst = os.path.join(output_subfolder, csv_file)
                    shutil.copy2(csv_src, csv_dst)
                    print(f"Copied: {csv_file} to {output_subfolder}")
        else:
            print(f"Skipped: {folder_name} (hanya 1 atau 0 file EDF)")

# Gunakan fungsi
input_path = r"D:\TUSZ_OUTPUT"
output_path = r"D:\TUSZ_OUTPUT\Pemisah_EDF"

separate_edf_files(input_path, output_path)