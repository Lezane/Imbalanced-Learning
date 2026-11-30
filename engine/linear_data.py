import os
import urllib.request
import zipfile
import numpy as np
import pandas as pd

def load_year_prediction_msd():
    url = "https://archive.ics.uci.edu/static/public/203/yearpredictionmsd.zip"
    zip_name = "yearpredictionmsd.zip"
    extract_dir = "yearpredictionmsd_data"
    if not os.path.exists(zip_name):
        print("Downloading YearPredictionMSD (this may take a minute)...")
        urllib.request.urlretrieve(url, zip_name)
    if not os.path.exists(extract_dir):
        print("Extracting YearPredictionMSD...")
        with zipfile.ZipFile(zip_name, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
    file_path = os.path.join(extract_dir, "YearPredictionMSD.txt")
    if not os.path.exists(file_path) and os.path.exists(file_path + ".zip"):
        with zipfile.ZipFile(file_path + ".zip") as archive:
            archive.extractall(extract_dir)
    print(f"Loading {file_path}...")
    df = pd.read_csv(file_path, header=None)
    y = df.iloc[:, 0].values.astype(np.float32)
    X = df.iloc[:, 1:].values.astype(np.float32)
    return X, y

def load_superconductivity():
    url = "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip"
    zip_name = "superconductivty.zip"
    extract_dir = "superconductivty_data"
    if not os.path.exists(zip_name):
        print("Downloading Superconductivity...")
        urllib.request.urlretrieve(url, zip_name)
    if not os.path.exists(extract_dir):
        print("Extracting Superconductivity...")
        with zipfile.ZipFile(zip_name, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
    file_path = os.path.join(extract_dir, "train.csv")
    if not os.path.exists(file_path) and os.path.exists(file_path + ".zip"):
        with zipfile.ZipFile(file_path + ".zip") as archive:
            archive.extractall(extract_dir)
    print(f"Loading {file_path}...")
    df = pd.read_csv(file_path)
    y = df['critical_temp'].values.astype(np.float32)
    X = df.drop('critical_temp', axis=1).values.astype(np.float32)
    return X, y

def preprocess_data(X_raw, y_raw):
    n_samples = X_raw.shape[0]
    X_mean = np.mean(X_raw, axis=0)
    X_std = np.std(X_raw, axis=0)
    X_std[X_std == 0] = 1.0
    X_centered = (X_raw - X_mean) / (X_std * np.sqrt(n_samples))

    y_mean = np.mean(y_raw)
    y_std = np.std(y_raw)
    y_centered = (y_raw - y_mean) / (y_std * np.sqrt(n_samples))
    return X_centered, y_centered

def get_minority_indices(X, k):
    row_norms = np.sum(X**2, axis=1)
    minority_idx = np.argsort(-row_norms)[:k]
    return minority_idx
