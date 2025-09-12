# Script to process and aggregate insider trading data


#!/usr/bin/env python3
import os
import subprocess

# Paths
BASE_DIR = "/data/temp"
OUTPUT_DIR = "/data/trades_data"
# SCRIPT = "scripts/extract_form4_Q.py"

# Make sure output dir exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Loop through all folders
for folder in sorted(os.listdir(BASE_DIR)):
    if folder.endswith("_form345"):
        input_path = os.path.join(BASE_DIR, folder)
        output_csv = os.path.join(OUTPUT_DIR, f"{folder}.csv")

        cmd = [
            "caffeinate",
            "-i",
            "python",
            "-m",
            "scripts.extract_form4_Q",
            input_path,
            "--out", "both",
            "--csv", output_csv
        ]

        print(f"Processing {folder}...")
        subprocess.run(cmd, check=True)

print("✅ All folders processed!")
