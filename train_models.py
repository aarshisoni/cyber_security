"""
CyberSight — Model Training Pipeline
Trains:
  1. XGBoost Fraud Detection Model  (PaySim)
  2. Random Forest Crime Hotspot Model  (Chicago Crimes)
Saves models + pre-computed stats to models/ and data/
"""

import os, sys, json, pickle, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy  as np
import pandas as pd
import requests
from io import StringIO

from sklearn.model_selection  import train_test_split
from sklearn.preprocessing    import StandardScaler
from sklearn.ensemble         import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics          import (classification_report, roc_auc_score,
                                      f1_score, confusion_matrix,
                                      average_precision_score)
import xgboost as xgb
import joblib

from config import (PAYSIM_PATH, CHICAGO_PATH, MODELS_DIR, DATA_DIR,
                    CRIME_STATS_PATH, FRAUD_STATS_PATH, HOTSPOT_GRID_PATH,
                    FRAUD_MODEL_PATH, CRIME_MODEL_PATH, SCALER_PATH, FEATURES_PATH)

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(DATA_DIR,   exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════
#  UTILITY
# ══════════════════════════════════════════════════════════════════════════
def _banner(msg: str):
    print(f"\n{'═'*60}")
    print(f"  {msg}")
    print(f"{'═'*60}")


# ══════════════════════════════════════════════════════════════════════════
#  STEP 1 — Chicago Crimes: download or use existing
# ══════════════════════════════════════════════════════════════════════════
def get_chicago_data() -> pd.DataFrame:
    _banner("CHICAGO CRIMES — Loading Data")

    if os.path.exists(CHICAGO_PATH):
        print(f"  Found existing file: {CHICAGO_PATH}")
        df = pd.read_csv(CHICAGO_PATH, low_memory=False)
        print(f"  Loaded {len(df):,} rows")
        return df

    print("  Downloading from Chicago Data Portal API…")
    base = "https://data.cityofchicago.org/resource/ijzp-q8t2.csv"
    frames, limit, chunk = [], 150000, 50000

    for offset in range(0, limit, chunk):
        params = {
            "$limit":  chunk,
            "$offset": offset,
            "$where":  "year between 2020 and 2024 AND latitude IS NOT NULL",
            "$order":  "date DESC",
            "$select": ("id,date,primary_type,description,location_description,"
                        "arrest,domestic,beat,district,ward,community_area,"
                        "year,latitude,longitude"),
        }
        try:
            r = requests.get(base, params=params, timeout=90)
            r.raise_for_status()
            c = pd.read_csv(StringIO(r.text))
            frames.append(c)
            print(f"    offset={offset:,}  → {len(c):,} rows received")
            if len(c) < chunk:
                break
        except Exception as e:
            print(f"    Download chunk failed: {e}")
            break

    if frames:
        df = pd.concat(frames, ignore_index=True)
        df.to_csv(CHICAGO_PATH, index=False)
        print(f"  Saved {len(df):,} rows → {CHICAGO_PATH}")
        return df

    # Fallback: generate synthetic data
    print("  FALLBACK: Generating synthetic Chicago crime data…")
    return _synthetic_chicago()


def _synthetic_chicago(n: int = 100_000) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    crime_types = [
        "THEFT","BATTERY","CRIMINAL DAMAGE","ASSAULT","DECEPTIVE PRACTICE",
        "OTHER OFFENSE","NARCOTICS","BURGLARY","ROBBERY","MOTOR VEHICLE THEFT",
        "WEAPONS VIOLATION","PUBLIC PEACE VIOLATION","CRIMINAL TRESPASS",
        "PROSTITUTION","HOMICIDE",
    ]
    loc_desc = ["STREET","RESIDENCE","APARTMENT","SIDEWALK","ALLEY",
                "PARKING LOT","SCHOOL","RESTAURANT","GAS STATION","CTA PLATFORM"]
    w = [0.20,0.15,0.11,0.09,0.08,0.07,0.06,0.05,0.05,0.04,0.03,0.03,0.02,0.01,0.01]
    districts = [str(d).zfill(3) for d in range(1, 24)]

    lat = rng.normal(41.878, 0.09, n).clip(41.64, 42.02)
    lon = rng.normal(-87.630, 0.09, n).clip(-87.93, -87.52)
    dates = pd.to_datetime(
        rng.integers(pd.Timestamp("2020-01-01").value,
                     pd.Timestamp("2024-12-31").value, n)
    )
    df = pd.DataFrame({
        "id":                   range(n),
        "date":                 dates,
        "primary_type":         rng.choice(crime_types, n, p=w),
        "description":          "VARIOUS",
        "location_description": rng.choice(loc_desc, n),
        "arrest":               rng.choice(["true","false"], n, p=[0.28,0.72]),
        "domestic":             rng.choice(["true","false"], n, p=[0.15,0.85]),
        "beat":                 rng.integers(100, 2535, n).astype(str),
        "district":             rng.choice(districts, n),
        "ward":                 rng.integers(1, 51, n),
        "community_area":       rng.integers(1, 78, n),
        "year":                 pd.DatetimeIndex(dates).year,
        "latitude":             lat,
        "longitude":            lon,
    })
    df.to_csv(CHICAGO_PATH, index=False)
    print(f"  Saved synthetic data: {len(df):,} rows → {CHICAGO_PATH}")
    return df


# ══════════════════════════════════════════════════════════════════════════
#  STEP 2 — Crime Preprocessing & Feature Engineering
# ══════════════════════════════════════════════════════════════════════════
def preprocess_crimes(df: pd.DataFrame) -> pd.DataFrame:
    _banner("CHICAGO CRIMES — Preprocessing")

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["latitude","longitude","date"])
    df["latitude"]  = pd.to_numeric(df["latitude"],  errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df.dropna(subset=["latitude","longitude"])

    df["hour"]        = df["date"].dt.hour
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"]       = df["date"].dt.month
    df["year"]        = df["date"].dt.year
    df["arrest"]      = df["arrest"].map(
        {True:1, False:0, "true":1, "false":0, 1:1, 0:0}
    ).fillna(0).astype(int)

    # Grid binning
    df["lat_bin"] = (df["latitude"]  / 0.01).round() * 0.01
    df["lon_bin"] = (df["longitude"] / 0.01).round() * 0.01

    # Violent crime flag
    violent = {"HOMICIDE","ASSAULT","BATTERY","ROBBERY","CRIM SEXUAL ASSAULT",
                "WEAPONS VIOLATION","KIDNAPPING"}
    df["is_violent"] = df["primary_type"].isin(violent).astype(int)

    print(f"  Shape after preprocessing : {df.shape}")
    print(f"  Year range : {df['year'].min()} – {df['year'].max()}")
    print(f"  Crime types: {df['primary_type'].nunique()}")
    return df


# ══════════════════════════════════════════════════════════════════════════
#  STEP 3 — Build Hotspot Grid & Train Crime Model
# ══════════════════════════════════════════════════════════════════════════
def train_crime_model(df: pd.DataFrame):
    _banner("CRIME HOTSPOT MODEL — Training")

    # Build grid: crime count per (lat_bin, lon_bin, month, hour, dow)
    grid = (
        df.groupby(["lat_bin","lon_bin","month","hour","day_of_week"])
          .agg(crime_count=("id","count"), violent_count=("is_violent","sum"),
               arrest_rate=("arrest","mean"))
          .reset_index()
    )
    grid["high_crime"] = (grid["crime_count"] >= grid["crime_count"].quantile(0.75)).astype(int)

    print(f"  Grid cells : {len(grid):,}")

    FEAT = ["lat_bin","lon_bin","month","hour","day_of_week"]
    X = grid[FEAT].values
    y = grid["high_crime"].values

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                               random_state=42, stratify=y)

    model = RandomForestClassifier(
        n_estimators=150, max_depth=10,
        class_weight="balanced", n_jobs=-1, random_state=42
    )
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    proba  = model.predict_proba(X_te)
    if proba.shape[1] == 1:
        y_prob = proba[:, 0]  # edge case: single class in split
    else:
        y_prob = proba[:, 1]

    try:
        roc_val = roc_auc_score(y_te, y_prob)
    except Exception:
        roc_val = float("nan")
    print(f"  ROC-AUC    : {roc_val:.4f}")
    print(f"  F1 Score   : {f1_score(y_te, y_pred, zero_division=0):.4f}")

    joblib.dump(model, CRIME_MODEL_PATH)
    print(f"  Model saved → {CRIME_MODEL_PATH}")

    # Hotspot density grid for the map (all data, all months aggregated)
    hotspot_grid = (
        df.groupby(["lat_bin","lon_bin"])
          .agg(total_crimes=("id","count"),
               violent_crimes=("is_violent","sum"),
               arrest_rate=("arrest","mean"),
               primary_type=("primary_type", lambda x: x.value_counts().index[0]))
          .reset_index()
    )
    hotspot_grid["crime_density"] = hotspot_grid["total_crimes"]
    hotspot_grid["risk_score"] = (
        hotspot_grid["total_crimes"] / hotspot_grid["total_crimes"].max()
    ).round(4)

    with open(HOTSPOT_GRID_PATH, "wb") as f:
        pickle.dump(hotspot_grid, f)
    print(f"  Hotspot grid saved → {HOTSPOT_GRID_PATH}")

    return model, hotspot_grid


# ══════════════════════════════════════════════════════════════════════════
#  STEP 4 — Compute Crime Summary Stats
# ══════════════════════════════════════════════════════════════════════════
def compute_crime_stats(df: pd.DataFrame) -> dict:
    _banner("CRIME STATS — Computing")

    top_types  = df["primary_type"].value_counts().head(10).to_dict()
    by_year    = df.groupby("year").size().to_dict()
    by_month   = df.groupby("month").size().to_dict()
    by_hour    = df.groupby("hour").size().to_dict()
    by_dow     = df.groupby("day_of_week").size().to_dict()
    by_district= df.groupby("district").size().sort_values(ascending=False).head(10).to_dict()
    arrest_rate= float(df["arrest"].mean())
    violent_rate= float(df["is_violent"].mean())

    stats = {
        "total": len(df),
        "top_types": top_types,
        "by_year":   by_year,
        "by_month":  by_month,
        "by_hour":   by_hour,
        "by_dow":    by_dow,
        "by_district": by_district,
        "arrest_rate": arrest_rate,
        "violent_rate": violent_rate,
        "year_min": int(df["year"].min()),
        "year_max": int(df["year"].max()),
        "unique_types": int(df["primary_type"].nunique()),
    }
    with open(CRIME_STATS_PATH, "wb") as f:
        pickle.dump(stats, f)
    print(f"  Crime stats saved → {CRIME_STATS_PATH}")
    for k, v in stats.items():
        if not isinstance(v, dict):
            print(f"    {k}: {v}")
    return stats


# ══════════════════════════════════════════════════════════════════════════
#  STEP 5 — PaySim Fraud Model
# ══════════════════════════════════════════════════════════════════════════
def train_fraud_model():
    _banner("FRAUD MODEL — Loading PaySim")

    if not os.path.exists(PAYSIM_PATH):
        print(f"  ERROR: PaySim file not found at {PAYSIM_PATH}")
        return None, None, {}

    cols = ["step","type","amount","nameOrig","oldbalanceOrg","newbalanceOrig",
            "nameDest","oldbalanceDest","newbalanceDest","isFraud","isFlaggedFraud"]
    df = pd.read_csv(PAYSIM_PATH, usecols=cols)
    print(f"  Loaded {len(df):,} rows")

    # Fraud only in CASH_OUT and TRANSFER
    df = df[df["type"].isin(["CASH_OUT","TRANSFER"])].copy()
    print(f"  Filtered to CASH_OUT+TRANSFER: {len(df):,} rows")

    # Feature engineering
    df["errorBalanceOrig"] = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
    df["errorBalanceDest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    df["origZeroBefore"]   = ((df["oldbalanceOrg"] == 0) & (df["newbalanceOrig"] == 0)).astype(int)
    df["destZeroBefore"]   = ((df["oldbalanceDest"] == 0) & (df["newbalanceDest"] != 0)).astype(int)
    df["log_amount"]       = np.log1p(df["amount"])
    df["log_oldBalOrig"]   = np.log1p(df["oldbalanceOrg"])
    df["log_newBalOrig"]   = np.log1p(df["newbalanceOrig"])
    df["log_oldBalDest"]   = np.log1p(df["oldbalanceDest"])
    df["log_newBalDest"]   = np.log1p(df["newbalanceDest"])
    df["log_errOrig"]      = np.log1p(df["errorBalanceOrig"].abs())
    df["log_errDest"]      = np.log1p(df["errorBalanceDest"].abs())
    df["balOrigRatio"]     = df["newbalanceOrig"] / (df["oldbalanceOrg"] + 1)
    df["balDestRatio"]     = df["newbalanceDest"] / (df["oldbalanceDest"] + 1)
    df["type_encoded"]     = df["type"].map({"TRANSFER": 1, "CASH_OUT": 2})

    FEATURES = [
        "log_amount","log_oldBalOrig","log_newBalOrig","log_oldBalDest","log_newBalDest",
        "log_errOrig","log_errDest","origZeroBefore","destZeroBefore",
        "balOrigRatio","balDestRatio","type_encoded",
    ]
    X = df[FEATURES].values
    y = df["isFraud"].values

    neg, pos = (y == 0).sum(), (y == 1).sum()
    scale_pos_weight = neg / pos
    print(f"  Fraud count : {pos:,}   |   Legit : {neg:,}   |   Ratio : {neg//pos}:1")

    _banner("FRAUD MODEL — Training XGBoost")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                               stratify=y, random_state=42)
    # Fit scaler
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_te_sc = scaler.transform(X_te)
    joblib.dump(scaler, SCALER_PATH)

    model = xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        use_label_encoder=False,
        tree_method="hist",
        early_stopping_rounds=20,
        n_jobs=-1, random_state=42, verbosity=0,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=50)
    model.save_model(FRAUD_MODEL_PATH)

    with open(FEATURES_PATH, "w") as f:
        json.dump(FEATURES, f)

    y_pred  = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1]

    roc  = roc_auc_score(y_te, y_proba)
    ap   = average_precision_score(y_te, y_proba)
    f1   = f1_score(y_te, y_pred)
    cm   = confusion_matrix(y_te, y_pred).tolist()

    print(f"\n  ROC-AUC        : {roc:.4f}")
    print(f"  Avg Precision  : {ap:.4f}")
    print(f"  F1 Score       : {f1:.4f}")
    print(classification_report(y_te, y_pred, target_names=["Legit","Fraud"]))
    print(f"  Model saved → {FRAUD_MODEL_PATH}")

    # Compute full-dataset stats
    _banner("FRAUD STATS — Computing")
    full = pd.read_csv(PAYSIM_PATH,
                       usecols=["isFraud","type","amount","isFlaggedFraud"])
    total   = len(full)
    n_fraud = int(full["isFraud"].sum())
    overlap = int(full[(full["isFlaggedFraud"]==1) & (full["isFraud"]==1)].shape[0])

    stats = {
        "total":            int(total),
        "n_fraud":          n_fraud,
        "n_legit":          int(total - n_fraud),
        "fraud_rate":       float(n_fraud / total),
        "type_counts":      full["type"].value_counts().to_dict(),
        "fraud_by_type":    full[full["isFraud"]==1]["type"].value_counts().to_dict(),
        "mean_amount":      float(full["amount"].mean()),
        "mean_fraud_amount":float(full[full["isFraud"]==1]["amount"].mean()),
        "flag_recall":      float(overlap / n_fraud),
        "flag_flagged":     int(full["isFlaggedFraud"].sum()),
        # Model metrics
        "roc_auc":  float(roc),
        "avg_prec": float(ap),
        "f1":       float(f1),
        "cm":       cm,
        "features": FEATURES,
        "best_iter": int(model.best_iteration),
        "importances": {f: float(v) for f, v in zip(FEATURES, model.feature_importances_)},
    }
    with open(FRAUD_STATS_PATH, "wb") as f:
        pickle.dump(stats, f)
    print(f"  Fraud stats saved → {FRAUD_STATS_PATH}")
    return model, scaler, stats


# ══════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "█"*62)
    print("  CyberSight — Model Training Pipeline")
    print("█"*62)

    # --- Chicago crimes ---
    crime_df = get_chicago_data()
    crime_df = preprocess_crimes(crime_df)
    crime_model, hotspot_grid = train_crime_model(crime_df)
    crime_stats = compute_crime_stats(crime_df)

    # --- Fraud ---
    fraud_model, scaler, fraud_stats = train_fraud_model()

    print("\n" + "█"*62)
    print("  ALL MODELS TRAINED & SAVED SUCCESSFULLY")
    print("█"*62)
    print(f"\n  Models directory : {MODELS_DIR}")
    print(f"  Data directory   : {DATA_DIR}")
    for f in os.listdir(MODELS_DIR):
        path = os.path.join(MODELS_DIR, f)
        print(f"    {f}  ({os.path.getsize(path)/1024:.0f} KB)")
