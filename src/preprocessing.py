# src/preprocessing.py
from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# -----------------------------
# Common helpers
# -----------------------------
def drop_unnamed(df: pd.DataFrame) -> pd.DataFrame:
    drop_cols = [c for c in df.columns if c.lower().startswith("unnamed")]
    return df.drop(columns=drop_cols) if drop_cols else df


def scale_pos_weight(y: pd.Series) -> float:
    y = pd.Series(y).astype(int)
    neg = float((y == 0).sum())
    pos = float((y == 1).sum())
    return (neg / pos) if pos > 0 else 1.0


def print_balance(name: str, y: pd.Series):
    y = pd.Series(y).astype(int)
    vc = y.value_counts(dropna=False)
    pct = (vc / len(y) * 100).round(6)
    out = pd.DataFrame({"count": vc, "percent": pct})
    print(f"\n{name} class balance:")
    print(out)
    print(f"{name} fraud rate: {y.mean():.6%}")


# -----------------------------
# Frequency encoding (safe for high-cardinality)
# Fit on TRAIN only to avoid leakage
# -----------------------------
def fit_frequency_maps(df_train: pd.DataFrame, cols: List[str]) -> Dict[str, pd.Series]:
    maps: Dict[str, pd.Series] = {}
    for c in cols:
        freq = df_train[c].astype(str).value_counts(normalize=True)
        maps[c] = freq
    return maps


def apply_frequency_maps(df: pd.DataFrame, maps: Dict[str, pd.Series]) -> pd.DataFrame:
    out = df.copy()
    for c, freq in maps.items():
        out[c] = out[c].astype(str).map(freq).fillna(0.0).astype(np.float32)
    return out


def _safe_to_datetime(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce")


# -----------------------------
# ULB preprocessing → ulb_pack
# -----------------------------
def make_ulb_pack(
    df: pd.DataFrame,
    scale_amount_time: bool = True,
) -> Dict:
    """
    Returns:
      ulb_pack = {
        "name": "ULB",
        "X_tab": pd.DataFrame float32,
        "y": pd.Series int,
        "meta": pd.DataFrame with timestamp/entity_id/amount,
        "raw_context": original df copy,
        "feature_cols": list[str],
        "scalers": dict
      }
    """
    df = drop_unnamed(df).copy()

    if "Class" not in df.columns:
        raise ValueError("ULB expected 'Class' column.")

    y = df["Class"].astype(int)

    # meta for later (LSTM/LLM)
    meta = pd.DataFrame({
        "timestamp": df.get("Time", pd.Series([np.nan] * len(df))),
        "entity_id": pd.Series([np.nan] * len(df)),  # no card/customer id in ULB
        "amount": df.get("Amount", pd.Series([np.nan] * len(df))),
    })

    raw_context = df.copy()

    # Build X_tab
    X = df.drop(columns=["Class"], errors="ignore").copy()

    scalers = {}
    if scale_amount_time:
        if "Amount" in X.columns:
            sc_amt = StandardScaler()
            X["scaled_amount"] = sc_amt.fit_transform(X[["Amount"]]).astype(np.float32)
            X = X.drop(columns=["Amount"])
            scalers["amount"] = sc_amt

        if "Time" in X.columns:
            sc_time = StandardScaler()
            X["scaled_time"] = sc_time.fit_transform(X[["Time"]]).astype(np.float32)
            X = X.drop(columns=["Time"])
            scalers["time"] = sc_time

    # Ensure numeric float32
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(np.float32)

    feature_cols = list(X.columns)

    print(f"ULB Loaded: X_tab={X.shape}, y={y.shape}")
    print_balance("ULB", y)
    print(f"ULB scale_pos_weight (global): {scale_pos_weight(y):.2f}")

    return {
        "name": "ULB",
        "X_tab": X,
        "y": y,
        "meta": meta,
        "raw_context": raw_context,
        "feature_cols": feature_cols,
        "scalers": scalers,
    }


# -----------------------------
# Transactions preprocessing → trans_pack
# -----------------------------
def make_trans_pack(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cat_cols: List[str] | None = None,
    scale_numeric_cols: List[str] | None = None,
) -> Dict:
    """
    Returns:
      trans_pack = {
        "name": "TRANSACTIONS",
        "X_train_tab": pd.DataFrame float32,
        "y_train": pd.Series int,
        "X_test_tab": pd.DataFrame float32,
        "y_test": pd.Series int,
        "meta_train": pd.DataFrame (timestamp/entity_id/amount),
        "meta_test": pd.DataFrame,
        "raw_train": pd.DataFrame,
        "raw_test": pd.DataFrame,
        "feature_cols": list[str],
        "freq_maps": dict,
        "scalers": dict
      }
    """
    train_df = drop_unnamed(train_df).copy()
    test_df = drop_unnamed(test_df).copy()

    if "is_fraud" not in train_df.columns:
        raise ValueError("Transactions expected 'is_fraud' column in train_df.")
    if "is_fraud" not in test_df.columns:
        raise ValueError("Transactions expected 'is_fraud' column in test_df.")

    # Mark set types and concat for consistent transforms
    train_df["_set_type"] = "train"
    test_df["_set_type"] = "test"
    full_df = pd.concat([train_df, test_df], axis=0, ignore_index=True)

    # Parse datetime and add tiny time features (helps XGB; also for LSTM later)
    if "trans_date_trans_time" in full_df.columns:
        full_df["trans_date_trans_time"] = _safe_to_datetime(full_df["trans_date_trans_time"])
        full_df["hour"] = full_df["trans_date_trans_time"].dt.hour.fillna(-1).astype(np.int16)
        full_df["day_of_week"] = full_df["trans_date_trans_time"].dt.dayofweek.fillna(-1).astype(np.int16)
    else:
        full_df["hour"] = -1
        full_df["day_of_week"] = -1

    # raw_context BEFORE encoding for LLM explanations
    raw_context = full_df.copy()

    # meta for sequences
    meta = pd.DataFrame({
        "timestamp": full_df.get("trans_date_trans_time", pd.Series([pd.NaT] * len(full_df))),
        "entity_id": full_df.get("cc_num", pd.Series([np.nan] * len(full_df))).astype(str),
        "amount": full_df.get("amt", pd.Series([np.nan] * len(full_df))),
    })

    # Decide which categorical columns to freq-encode
    if cat_cols is None:
        cat_cols = [c for c in ["category", "merchant", "gender", "job", "city", "state"] if c in full_df.columns]

    is_train_mask = full_df["_set_type"].eq("train")

    # Fit frequency maps on TRAIN only (leakage-safe)
    freq_maps = fit_frequency_maps(full_df.loc[is_train_mask, :], cat_cols)
    full_enc = apply_frequency_maps(full_df, freq_maps)

    # Labels
    y_all = full_enc["is_fraud"].astype(int)

    # Columns to drop from X_tab
    drop_cols = [
        "_set_type",
        "is_fraud",
        # PII / text / ids not for XGB features
        "first", "last", "street", "dob", "zip",
        "trans_num",
        "cc_num",
        "trans_date_trans_time",
    ]
    drop_cols += [c for c in full_enc.columns if c.lower().startswith("unnamed")]

    X = full_enc.drop(columns=drop_cols, errors="ignore").copy()

    # Ensure numeric
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0.0)

    # Scale selected numeric columns (optional but good)
    scalers = {}
    if scale_numeric_cols is None:
        # keep minimal + safe
        scale_numeric_cols = [c for c in ["amt", "city_pop", "lat", "long", "merch_lat", "merch_long"] if c in X.columns]

    if scale_numeric_cols:
        sc_num = StandardScaler()
        X[scale_numeric_cols] = sc_num.fit_transform(X[scale_numeric_cols].values).astype(np.float32)
        scalers["numeric"] = sc_num

    # Cast float32 for XGBoost
    X = X.astype(np.float32)

    # Split back
    X_train = X.loc[is_train_mask].reset_index(drop=True)
    y_train = y_all.loc[is_train_mask].reset_index(drop=True)

    X_test = X.loc[~is_train_mask].reset_index(drop=True)
    y_test = y_all.loc[~is_train_mask].reset_index(drop=True)

    meta_train = meta.loc[is_train_mask].reset_index(drop=True)
    meta_test = meta.loc[~is_train_mask].reset_index(drop=True)

    raw_train = raw_context.loc[is_train_mask].reset_index(drop=True)
    raw_test = raw_context.loc[~is_train_mask].reset_index(drop=True)

    feature_cols = list(X_train.columns)

    print(f"Transactions Loaded: X_train_tab={X_train.shape}, X_test_tab={X_test.shape}")
    print_balance("Transactions TRAIN", y_train)
    print_balance("Transactions TEST", y_test)
    print(f"Transactions scale_pos_weight (train): {scale_pos_weight(y_train):.2f}")

    return {
        "name": "TRANSACTIONS",
        "X_train_tab": X_train,
        "y_train": y_train,
        "X_test_tab": X_test,
        "y_test": y_test,
        "meta_train": meta_train,
        "meta_test": meta_test,
        "raw_train": raw_train,
        "raw_test": raw_test,
        "feature_cols": feature_cols,
        "freq_maps": freq_maps,
        "scalers": scalers,
    }
