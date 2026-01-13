# src/ingestion.py
from __future__ import annotations

from pathlib import Path
from typing import Tuple
import pandas as pd


def kaggle_input_root() -> Path:
    # Kaggle datasets mounted under /kaggle/input
    return Path("/kaggle/input")


def find_file(root: str | Path, filename: str) -> Path:
    """Find a file anywhere under root by exact name."""
    root = Path(root)
    matches = list(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find '{filename}' under '{root}'.")
    # prefer the shortest path (usually correct dataset mount)
    matches.sort(key=lambda p: len(str(p)))
    return matches[0]


def load_ulb_creditcard(input_root: str | Path | None = None) -> pd.DataFrame:
    """
    Loads ULB creditcard.csv with columns:
      Time, V1..V28, Amount, Class
    """
    root = Path(input_root) if input_root else kaggle_input_root()
    path = find_file(root, "creditcard.csv")
    df = pd.read_csv(path)

    required = {"Time", "Amount", "Class"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"ULB creditcard.csv missing columns: {missing}")

    return df


def load_ccfdt_transactions(
    input_root: str | Path | None = None,
    train_name: str = "fraudTrain.csv",
    test_name: str = "fraudTest.csv",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads Kaggle Credit Card Transactions dataset:
      fraudTrain.csv / fraudTest.csv

    Expected columns include:
      trans_date_trans_time, cc_num, amt, is_fraud
    """
    root = Path(input_root) if input_root else kaggle_input_root()
    train_path = find_file(root, train_name)
    test_path = find_file(root, test_name)

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    for name, df in [("train", train_df), ("test", test_df)]:
        required = {"is_fraud", "cc_num", "trans_date_trans_time", "amt"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"CCFDT {name} missing columns: {missing}")

    return train_df, test_df
