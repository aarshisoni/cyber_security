"""
CyberSight — Global Paths & Configuration
"""
import os
import copy

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "data")
MODELS_DIR  = os.path.join(BASE_DIR, "models")

# PaySim lives one level up from CyberSight/
PAYSIM_PATH = os.path.normpath(
    os.path.join(BASE_DIR, "..", "PS_20174392719_1491204439457_log.csv")
)

# Chicago crimes downloaded to data/
CHICAGO_PATH = os.path.join(DATA_DIR, "chicago_crimes.csv")

# Pre-computed stats saved by train_models.py
CRIME_STATS_PATH = os.path.join(DATA_DIR, "crime_stats.pkl")
FRAUD_STATS_PATH = os.path.join(DATA_DIR, "fraud_stats.pkl")
HOTSPOT_GRID_PATH = os.path.join(DATA_DIR, "hotspot_grid.pkl")

# Model files
FRAUD_MODEL_PATH  = os.path.join(MODELS_DIR, "xgb_fraud.json")
CRIME_MODEL_PATH  = os.path.join(MODELS_DIR, "rf_hotspot.pkl")
SCALER_PATH       = os.path.join(MODELS_DIR, "scaler.pkl")
FEATURES_PATH     = os.path.join(MODELS_DIR, "selected_features.json")

# Ensure directories exist
os.makedirs(DATA_DIR,   exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Color palette
COLORS = {
    "primary":   "#00d4ff",
    "secondary": "#7c3aed",
    "success":   "#10b981",
    "warning":   "#f59e0b",
    "danger":    "#ef4444",
    "text":      "#e8eaf6",
    "subtext":   "#8892b0",
    "bg_dark":   "#0a0e1a",
    "bg_card":   "#0d1724",
}

PLOTLY_TEMPLATE = dict(
    layout=dict(
        paper_bgcolor="#0d1724",
        plot_bgcolor="#0a0e1a",
        font=dict(color="#e8eaf6", family="Exo 2, sans-serif"),
        colorway=["#00d4ff","#7c3aed","#10b981","#f59e0b","#ef4444","#06b6d4","#8b5cf6"],
        xaxis=dict(gridcolor="#1a2535", zerolinecolor="#1a2535", linecolor="#1a2535"),
        yaxis=dict(gridcolor="#1a2535", zerolinecolor="#1a2535", linecolor="#1a2535"),
        margin=dict(t=40, r=30, b=40, l=60),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#1a2535"),
        hoverlabel=dict(bgcolor="#0d1724", bordercolor="#00d4ff",
                        font=dict(color="#e8eaf6")),
    )
)

# Shorthand axis style (use in explicit xaxis/yaxis dicts)
CYBER_AXIS = dict(gridcolor="#1a2535", zerolinecolor="#1a2535", linecolor="#1a2535")


def cyber_layout(**overrides) -> dict:
    """Return the base Plotly dark layout merged with per-chart overrides.

    Avoids 'multiple values for keyword argument' errors when a chart also
    needs to set margin=, xaxis=, yaxis=, legend=, etc.

    Usage:
        fig.update_layout(**cyber_layout(
            height=320,
            margin=dict(t=40, r=20, b=20, l=160),
            title=dict(text="My Chart", font=dict(size=13, color="#8892b0")),
            xaxis=dict(tickangle=-45, **CYBER_AXIS),
        ))
    """
    base = copy.deepcopy(PLOTLY_TEMPLATE["layout"])
    base.update(overrides)
    return base

