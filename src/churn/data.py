"""Download, verify and split the Cell2Cell data."""

import glob
import hashlib
import shutil
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATASET, EXPECTED_MD5, HOLDOUT_FILE, SEED, TRAIN_FILE


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_data(data_dir="data", verify=True):
    """Download both files from Kaggle if missing (public dataset, no API key), then check their checksums."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    if not all((data_dir / name).exists() for name in EXPECTED_MD5):
        import kagglehub

        src = kagglehub.dataset_download(DATASET)
        for name in EXPECTED_MD5:
            found = glob.glob(f"{src}/**/{name}", recursive=True)
            if not found:
                raise FileNotFoundError(f"{name} not found in the Kaggle download")
            shutil.copy(found[0], data_dir / name)
    if verify:
        for name, expected in EXPECTED_MD5.items():
            got = md5(data_dir / name)
            if got != expected:
                raise ValueError(f"{name}: checksum {got} does not match the expected {expected}")
    return data_dir


def read_cell2cell(path):
    """Read a Cell2Cell file the way the notebook does: empty cells and 'NA' are missing."""
    return pd.read_csv(path, na_values=["NA", ""], keep_default_na=False)


def load_labelled(data_dir="data"):
    return read_cell2cell(Path(data_dir) / TRAIN_FILE)


def load_holdout(data_dir="data"):
    return read_cell2cell(Path(data_dir) / HOLDOUT_FILE)


def features_and_target(df):
    """Churn as 1/0, and the 56 raw input columns (CustomerID is an identifier, not a feature)."""
    y = (df["Churn"] == "Yes").astype(int)
    X = df.drop(columns=["Churn", "CustomerID"])
    return X, y


def split(X, y, test_size=0.20):
    """The notebook's stratified 80/20 split, with the same seed, so the test set is identical."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)
