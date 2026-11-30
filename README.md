# CyberSight 🛡️ — AI-Powered Predictive Analytics for Cybercrime & Crime Patterns

> **CyberSight** is an interactive, dark-themed Streamlit dashboard that uses Machine Learning to predict crime hotspots, detect financial fraud, and visualise historical crime data for law enforcement agencies.

---

## 🚀 Features

| Module | Description |
|--------|-------------|
| 🏠 **Home** | Platform overview, animated KPI cards, crime trends, fraud summary |
| 🔍 **Crime Analysis** | Historical trends, geographic heatmaps, temporal patterns, arrest rates |
| 🗺️ **Hotspot Prediction** | Random Forest geospatial hotspot forecasting on interactive maps + 3D PyDeck hex layer |
| 💳 **Fraud Detection** | XGBoost classifier (ROC-AUC 0.9991), confusion matrix, feature importance, live scorer |
| 💰 **CashOut Analysis** | CASH_OUT & TRANSFER forensics — amount distribution, balance mismatch analysis |

---

## 📦 Datasets

- **Chicago Crimes Dataset** — 100K+ crime records (2020–2024) with geospatial coordinates
- **PaySim Financial Dataset** — 6.36M simulated financial transactions (`PS_20174392719_1491204439457_log.csv`)

---

## 🤖 ML Models

| Model | Purpose | Performance |
|-------|---------|-------------|
| Random Forest | Crime hotspot prediction on 96K spatial grid cells | — |
| XGBoost | Fraud transaction classification | ROC-AUC: **0.9991**, F1: **0.9249** |

---

## 🛠️ Installation & Setup

```bash
# 1. Clone the repository
git clone https://github.com/aarshisoni/cyber_security.git
cd cyber_security/CyberSight

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place PaySim dataset
#    Put PS_20174392719_1491204439457_log.csv in the parent directory (antigravity_DC/)

# 4. Train models (first time only)
python train_models.py

# 5. Launch the dashboard
streamlit run app.py
```

The app will open at **http://localhost:8501**

---

## 📁 Project Structure

```
CyberSight/
├── app.py                      # Home dashboard
├── config.py                   # Plotly theme, paths, constants
├── train_models.py             # ML training pipeline
├── requirements.txt
├── .streamlit/
│   └── config.toml             # Dark cyber theme
├── pages/
│   ├── 1_Crime_Analysis.py
│   ├── 2_Hotspot_Prediction.py
│   ├── 3_Fraud_Detection.py
│   └── 4_CashOut_Analysis.py
├── utils/
│   ├── styles.py               # Animated CSS, UI components
│   └── data_loader.py          # Cached data loaders
├── models/                     # Trained model files (auto-generated)
│   ├── xgb_fraud.json
│   ├── rf_hotspot.pkl
│   └── scaler.pkl
└── data/                       # Pre-computed stats (auto-generated)
    ├── crime_stats.pkl
    ├── fraud_stats.pkl
    └── hotspot_grid.pkl
```

---

## ✨ UI Highlights

- 🌌 **Dark cyber theme** — deep navy background, cyan/purple accents
- 🎬 **Hover animations** — KPI cards lift & glow, charts rise with shadow, module cards pulse radar rings
- 💫 **Shimmer text** — animated gradient shimmer on titles
- 🔵 **Blinking status dots** — live status indicators
- 🗺️ **Interactive maps** — Plotly density maps + PyDeck 3D HexLayer
- 📊 **Rich charts** — Plotly with custom dark theme throughout

---

## 📋 Requirements

- Python 3.9+
- Streamlit 1.55+
- Plotly 6.7+
- XGBoost 3.4+
- scikit-learn 1.8+
- pandas, numpy, pydeck, joblib

See `requirements.txt` for full list.

---

**Built with ❤️ using Streamlit · Plotly · XGBoost · Random Forest · PyDeck**
