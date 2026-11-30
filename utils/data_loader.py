"""CyberSight — Cached Data Loaders"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import pickle
import requests
import streamlit as st
from config import (PAYSIM_PATH, CHICAGO_PATH, CRIME_STATS_PATH,
                    FRAUD_STATS_PATH, HOTSPOT_GRID_PATH, DATA_DIR)


# ─────────────────────────────────────────────────────────────
# CHICAGO CRIMES
# ─────────────────────────────────────────────────────────────

def _download_chicago(limit: int = 150000) -> pd.DataFrame:
    """Download Chicago crimes from the Socrata API."""
    base = "https://data.cityofchicago.org/resource/ijzp-q8t2.csv"
    frames = []
    chunk = 50000
    for offset in range(0, limit, chunk):
        params = {
            "$limit":  min(chunk, limit - offset),
            "$offset": offset,
            "$where":  "year between 2020 and 2024 AND latitude IS NOT NULL",
            "$order":  "date DESC",
            "$select": ("id,date,primary_type,description,location_description,"
                        "arrest,domestic,beat,district,ward,community_area,"
                        "year,latitude,longitude"),
        }
        try:
            r = requests.get(base, params=params, timeout=60)
            r.raise_for_status()
            from io import StringIO
            chunk_df = pd.read_csv(StringIO(r.text))
            frames.append(chunk_df)
            if len(chunk_df) < chunk:
                break
        except Exception:
            break
    if frames:
        return pd.concat(frames, ignore_index=True)
    return pd.DataFrame()


def _synthetic_chicago(n: int = 80000) -> pd.DataFrame:
    """Generate synthetic Chicago-like crime data as a fallback."""
    rng = np.random.default_rng(42)
    crime_types = [
        "THEFT", "BATTERY", "CRIMINAL DAMAGE", "ASSAULT", "DECEPTIVE PRACTICE",
        "OTHER OFFENSE", "NARCOTICS", "BURGLARY", "ROBBERY", "MOTOR VEHICLE THEFT",
        "WEAPONS VIOLATION", "PUBLIC PEACE VIOLATION", "CRIMINAL TRESPASS",
        "PROSTITUTION", "HOMICIDE",
    ]
    loc_desc = ["STREET","RESIDENCE","APARTMENT","SIDEWALK","ALLEY","PARKING LOT",
                "SCHOOL","RESTAURANT","GAS STATION","CTA PLATFORM"]
    weights_type = [0.20,0.15,0.11,0.09,0.08,0.07,0.06,0.05,0.05,0.04,0.03,0.03,0.02,0.01,0.01]
    districts  = [str(d).zfill(3) for d in range(1, 24)]

    # Chicago bounding box
    lat = rng.normal(41.878, 0.09, n).clip(41.64, 42.02)
    lon = rng.normal(-87.630, 0.09, n).clip(-87.93, -87.52)

    dates = pd.date_range("2020-01-01", "2024-12-31", periods=n)
    dates = dates[rng.integers(0, len(dates), n)]

    df = pd.DataFrame({
        "id":                 range(n),
        "date":               dates,
        "primary_type":       rng.choice(crime_types, n, p=weights_type),
        "description":        "VARIOUS",
        "location_description": rng.choice(loc_desc, n),
        "arrest":             rng.choice([True, False], n, p=[0.28, 0.72]),
        "domestic":           rng.choice([True, False], n, p=[0.15, 0.85]),
        "beat":               rng.integers(100, 2535, n).astype(str),
        "district":           rng.choice(districts, n),
        "ward":               rng.integers(1, 51, n),
        "community_area":     rng.integers(1, 78, n),
        "year":               pd.DatetimeIndex(dates).year,
        "latitude":           lat,
        "longitude":          lon,
    })
    return df


@st.cache_data(ttl=86400, show_spinner="📡 Loading Chicago crime data…")
def load_chicago_crimes() -> pd.DataFrame:
    if os.path.exists(CHICAGO_PATH):
        df = pd.read_csv(CHICAGO_PATH, parse_dates=["date"], low_memory=False)
    else:
        df = _download_chicago()
        if df.empty:
            df = _synthetic_chicago()
        else:
            os.makedirs(DATA_DIR, exist_ok=True)
            df.to_csv(CHICAGO_PATH, index=False)

        if df.empty:
            df = _synthetic_chicago()

    # Ensure date column
    if "date" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    df = df.dropna(subset=["latitude", "longitude"])
    df["latitude"]  = pd.to_numeric(df["latitude"],  errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df.dropna(subset=["latitude", "longitude"])

    # Feature engineering
    df["hour"]       = df["date"].dt.hour
    df["day_of_week"]= df["date"].dt.dayofweek
    df["month"]      = df["date"].dt.month
    df["year"]       = df["date"].dt.year
    df["arrest"]     = df["arrest"].map({True: 1, False: 0,
                                          "true": 1, "false": 0, 1: 1, 0: 0}).fillna(0).astype(int)
    if "is_violent" not in df.columns:
        violent = {"HOMICIDE", "ASSAULT", "BATTERY", "ROBBERY",
                   "CRIM SEXUAL ASSAULT", "WEAPONS VIOLATION", "KIDNAPPING"}
        df["is_violent"] = df["primary_type"].isin(violent).astype(int)
    return df


# ─────────────────────────────────────────────────────────────
# PAYSIM FRAUD
# ─────────────────────────────────────────────────────────────

def _resolve_paysim_path():
    """Return the first existing PaySim CSV path across standard locations, or None."""
    candidates = [
        PAYSIM_PATH,
        os.path.join(DATA_DIR, "PS_20174392719_1491204439457_log.csv"),
        os.path.join(os.path.dirname(DATA_DIR), "PS_20174392719_1491204439457_log.csv"),
    ]
    for path in candidates:
        norm = os.path.normpath(path)
        if os.path.exists(norm):
            return norm
    return None


def _engineer_paysim_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute derived balance and log features for PaySim transactions."""
    df["errorBalanceOrig"] = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
    df["errorBalanceDest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    df["origZeroBefore"]   = ((df["oldbalanceOrg"] == 0) & (df["newbalanceOrig"] == 0)).astype(int)
    df["destZeroBefore"]   = ((df["oldbalanceDest"] == 0) & (df["newbalanceDest"] != 0)).astype(int)
    df["log_amount"]       = np.log1p(df["amount"])
    df["log_errOrig"]      = np.log1p(df["errorBalanceOrig"].abs())
    df["log_errDest"]      = np.log1p(df["errorBalanceDest"].abs())
    df["balOrigRatio"]     = df["newbalanceOrig"] / (df["oldbalanceOrg"] + 1)
    df["balDestRatio"]     = df["newbalanceDest"] / (df["oldbalanceDest"] + 1)
    return df


def _synthetic_paysim(sample_n: int = 80_000) -> pd.DataFrame:
    """Generate a realistic PaySim-schema fallback sample when the full CSV is absent."""
    rng = np.random.default_rng(42)
    tx_types = ["CASH_OUT", "PAYMENT", "CASH_IN", "TRANSFER", "DEBIT"]
    tx_probs = [0.35, 0.34, 0.22, 0.08, 0.01]

    n_fraud = min(2000, max(500, sample_n // 50))
    n_legit = sample_n - n_fraud

    legit_types = rng.choice(tx_types, n_legit, p=tx_probs)
    legit_amt = np.expm1(rng.normal(10.8, 1.4, n_legit)).clip(10, 5_000_000)
    legit_old_o = np.where(rng.random(n_legit) < 0.3, 0.0,
                           legit_amt * rng.uniform(1.0, 4.0, n_legit))
    legit_new_o = np.where(legit_types == "CASH_IN",
                           legit_old_o + legit_amt,
                           np.maximum(0.0, legit_old_o - legit_amt))
    legit_old_d = np.where(rng.random(n_legit) < 0.35, 0.0,
                           rng.uniform(1_000, 3_000_000, n_legit))
    legit_new_d = np.where(legit_types == "PAYMENT", legit_old_d,
                           legit_old_d + legit_amt * rng.uniform(0.85, 1.05, n_legit))

    fraud_types = rng.choice(["CASH_OUT", "TRANSFER"], n_fraud, p=[0.5, 0.5])
    fraud_amt = np.expm1(rng.normal(13.2, 1.3, n_fraud)).clip(5_000, 10_000_000)
    fraud_old_o = fraud_amt * rng.uniform(0.95, 1.05, n_fraud)
    fraud_new_o = np.where(rng.random(n_fraud) < 0.9, 0.0, fraud_old_o * 0.05)
    fraud_old_d = np.where(rng.random(n_fraud) < 0.65, 0.0,
                           rng.uniform(1_000, 500_000, n_fraud))
    fraud_new_d = np.where(fraud_types == "CASH_OUT",
                           fraud_old_d + fraud_amt * rng.uniform(0.0, 0.9, n_fraud),
                           fraud_old_d)

    df = pd.DataFrame({
        "step":           np.concatenate([rng.integers(1, 744, n_legit),
                                          rng.integers(1, 744, n_fraud)]),
        "type":           np.concatenate([legit_types, fraud_types]),
        "amount":         np.concatenate([legit_amt, fraud_amt]).round(2),
        "oldbalanceOrg":  np.concatenate([legit_old_o, fraud_old_o]).round(2),
        "newbalanceOrig": np.concatenate([legit_new_o, fraud_new_o]).round(2),
        "oldbalanceDest": np.concatenate([legit_old_d, fraud_old_d]).round(2),
        "newbalanceDest": np.concatenate([legit_new_d, fraud_new_d]).round(2),
        "isFraud":        np.concatenate([np.zeros(n_legit, dtype=int),
                                          np.ones(n_fraud, dtype=int)]),
        "isFlaggedFraud": np.concatenate([np.zeros(n_legit, dtype=int),
                                          (fraud_amt > 8_000_000).astype(int)]),
    })
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return _engineer_paysim_features(df)


@st.cache_data(ttl=3600, show_spinner="💳 Loading PaySim transaction data…")
def load_paysim(sample_n: int = 500_000) -> pd.DataFrame:
    """Load a balanced sample of PaySim for dashboard visualizations."""
    paysim_file = _resolve_paysim_path()
    if paysim_file is None:
        return _synthetic_paysim(min(sample_n, 80_000))

    # Read full file but only needed columns
    cols = ["step","type","amount","nameOrig","oldbalanceOrg","newbalanceOrig",
            "nameDest","oldbalanceDest","newbalanceDest","isFraud","isFlaggedFraud"]
    df = pd.read_csv(paysim_file, usecols=cols)

    # Balance: take all fraud + sample from legit
    fraud = df[df["isFraud"] == 1]
    legit = df[df["isFraud"] == 0].sample(
        n=min(sample_n - len(fraud), len(df[df["isFraud"] == 0])),
        random_state=42
    )
    df = pd.concat([fraud, legit]).sample(frac=1, random_state=42).reset_index(drop=True)
    return _engineer_paysim_features(df)


@st.cache_data(ttl=3600, show_spinner="📊 Computing fraud statistics…")
def load_fraud_stats() -> dict:
    """Load pre-computed fraud stats (fast path) or compute from sample."""
    if os.path.exists(FRAUD_STATS_PATH):
        with open(FRAUD_STATS_PATH, "rb") as f:
            return pickle.load(f)
    paysim_file = _resolve_paysim_path()
    if paysim_file is not None:
        df_full = pd.read_csv(paysim_file, usecols=["isFraud", "type", "amount"])
    else:
        df_full = _synthetic_paysim(80_000)[["isFraud", "type", "amount"]]
    total   = len(df_full)
    n_fraud = df_full["isFraud"].sum()
    type_counts = df_full["type"].value_counts().to_dict()
    fraud_by_type = df_full[df_full["isFraud"] == 1]["type"].value_counts().to_dict()
    stats = {
        "total": int(total),
        "n_fraud": int(n_fraud),
        "n_legit": int(total - n_fraud),
        "fraud_rate": float(n_fraud / total),
        "type_counts": type_counts,
        "fraud_by_type": fraud_by_type,
        "mean_amount": float(df_full["amount"].mean()),
        "mean_fraud_amount": float(df_full[df_full["isFraud"] == 1]["amount"].mean()),
    }
    return stats


@st.cache_data(ttl=3600, show_spinner="🗺️ Loading hotspot grid…")
def load_hotspot_grid() -> pd.DataFrame:
    if os.path.exists(HOTSPOT_GRID_PATH):
        with open(HOTSPOT_GRID_PATH, "rb") as f:
            return pickle.load(f)
    return pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner="📈 Loading crime statistics…")
def load_crime_stats() -> dict:
    if os.path.exists(CRIME_STATS_PATH):
        with open(CRIME_STATS_PATH, "rb") as f:
            return pickle.load(f)
    return {}
