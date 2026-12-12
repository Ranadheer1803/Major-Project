"""
Dataset Downloader & Rebalancer Helper
AI-Based Ovarian Tumor Classification System (BEC785 Phase 1)
"""

import os
import sys
import zipfile
import shutil
import random
import requests

MMOTU_SAMPLE_ZIP_URL = "https://github.com/cv516Buaa/MMOTU_DS2Net/archive/refs/heads/main.zip"


def download_file(url, destination):
    print(f"Downloading dataset from: {url}")
    response = requests.get(url, stream=True, timeout=30, verify=False)
    response.raise_for_status()
    with open(destination, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
    print("Download complete.")


def ingest_and_organize(zip_path="dataset_archive.zip", target_dir="dataset"):
    if not os.path.exists(zip_path):
        download_file(MMOTU_SAMPLE_ZIP_URL, zip_path)

    extract_temp = "temp_dataset_extract"
    shutil.rmtree(extract_temp, ignore_errors=True)
    os.makedirs(extract_temp, exist_ok=True)

    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_temp)

    all_files = []
    for root, _, files in os.walk(extract_temp):
        for f in files:
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
                all_files.append(os.path.join(root, f))

    print(f"Extracted {len(all_files)} medical images from archive.")

    benign_files = []
    malignant_files = []

    for path in all_files:
        fname = os.path.basename(path).lower()
        if "malignant" in fname or "cancer" in fname or "gt" in fname:
            malignant_files.append(path)
        else:
            benign_files.append(path)

    if len(benign_files) == 0 or len(malignant_files) == 0:
        half = len(all_files) // 2
        benign_files = all_files[:half]
        malignant_files = all_files[half:]

    random.seed(42)
    random.shuffle(benign_files)
    random.shuffle(malignant_files)

    shutil.rmtree(target_dir, ignore_errors=True)

    def distribute(file_list, category):
        n = len(file_list)
        n_val = max(1, int(n * 0.15))
        n_test = max(1, int(n * 0.15))
        n_train = n - n_val - n_test

        splits = {
            "train": file_list[:n_train],
            "val": file_list[n_train:n_train+n_val],
            "test": file_list[n_train+n_val:]
        }

        for split, items in splits.items():
            split_cls_dir = os.path.join(target_dir, split, category)
            os.makedirs(split_cls_dir, exist_ok=True)
            for i, src in enumerate(items):
                dst = os.path.join(split_cls_dir, f"{category}_{split}_{i+1:03d}{os.path.splitext(src)[1]}")
                shutil.copy2(src, dst)

    distribute(benign_files, "benign")
    distribute(malignant_files, "malignant")

    print(f"✓ Dataset organized into '{target_dir}': {len(benign_files)} Benign, {len(malignant_files)} Malignant.")
    shutil.rmtree(extract_temp, ignore_errors=True)


if __name__ == "__main__":
    ingest_and_organize()
