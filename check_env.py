import os, sys
sys.path.insert(0, ".")

from config import cyber_layout, CYBER_AXIS, PLOTLY_TEMPLATE
print("config OK")

from utils.styles import inject_css, kpi_card, section_divider, page_header, alert_box
print("styles OK")

from utils.data_loader import load_fraud_stats, load_crime_stats, load_hotspot_grid
print("data_loader OK")

from config import FRAUD_MODEL_PATH, CRIME_MODEL_PATH, SCALER_PATH, FEATURES_PATH, DATA_DIR, MODELS_DIR
for label, path in [
    ("fraud model",  FRAUD_MODEL_PATH),
    ("crime model",  CRIME_MODEL_PATH),
    ("scaler",       SCALER_PATH),
    ("features",     FEATURES_PATH),
    ("data dir",     DATA_DIR),
    ("models dir",   MODELS_DIR),
]:
    status = "EXISTS" if os.path.exists(path) else "MISSING"
    print(f"  {label}: {status} -> {path}")

# Try loading plotly to catch version issues
import plotly
print("plotly version:", plotly.__version__)

import xgboost as xgb
print("xgboost version:", xgb.__version__)
