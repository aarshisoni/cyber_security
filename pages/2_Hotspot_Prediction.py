"""
CyberSight — Page 2: Hotspot Prediction
"""

import os, sys, pickle, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import pydeck as pdk

from utils.styles import inject_css, page_header, section_divider, kpi_card, alert_box, stat_badge, chart_box_open, chart_box_close, info_row
from utils.data_loader import load_chicago_crimes, load_hotspot_grid
from utils.geo_search import (
    PLOTLY_MAP_CONFIG,
    PYDECK_STYLE_MAP,
    add_fraud_markers_to_map,
    build_place_crime_points,
    build_place_hotspot_grid,
    get_place_fraud_transactions,
    render_location_search_bar,
    render_place_fraud_results,
)
from config import cyber_layout, CRIME_MODEL_PATH, HOTSPOT_GRID_PATH

st.set_page_config(page_title="Hotspot Prediction — CyberSight", page_icon="🗺️", layout="wide")
inject_css()
page_header("🗺️", "Crime Hotspot Prediction",
            "AI-powered geospatial crime density forecasting — Random Forest on spatial grid cells")

@st.cache_resource
def load_crime_model():
    if os.path.exists(CRIME_MODEL_PATH):
        return joblib.load(CRIME_MODEL_PATH)
    return None

model    = load_crime_model()
grid_df  = load_hotspot_grid()
crime_df = load_chicago_crimes()
model_ok = model is not None
grid_ok  = not grid_df.empty

if not model_ok or not grid_ok:
    alert_box("⚙️ Models/grid not found. Run <code>python train_models.py</code> first.", kind="warning")

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎛️ Prediction Controls")
    pred_month  = st.slider("Forecast Month", 1, 12, pd.Timestamp.now().month)
    pred_hour   = st.slider("Forecast Hour",  0, 23, 12)
    pred_dow    = st.selectbox("Day of Week",
                                ["Monday","Tuesday","Wednesday","Thursday",
                                 "Friday","Saturday","Sunday"], index=0)
    top_n       = st.slider("Top N Hotspot Zones", 5, 30, 10)
    show_pydeck = st.checkbox("Show 3-D HexLayer (PyDeck)", value=True)
    st.markdown("---")
    if grid_ok:
        st.metric("Grid cells", f"{len(grid_df):,}")
        st.metric("Total crimes indexed", f"{grid_df['total_crimes'].sum():,}")

dow_map = {"Monday":0,"Tuesday":1,"Wednesday":2,"Thursday":3,"Friday":4,"Saturday":5,"Sunday":6}
pred_dow_int = dow_map[pred_dow]

# ── Real-world location search & filter bar ───────────────────────────────────
section_divider("REAL-WORLD LOCATION SEARCH & FRAUD FILTER")
loc, map_style, _style_label, fraud_layer = render_location_search_bar(key_prefix="hotspot_geo")

# ── Run prediction ─────────────────────────────────────────────────────────────
if grid_ok:
    pred_grid = grid_df.copy()
    if model_ok:
        X_pred = np.column_stack([
            pred_grid["lat_bin"], pred_grid["lon_bin"],
            np.full(len(pred_grid), pred_month),
            np.full(len(pred_grid), pred_hour),
            np.full(len(pred_grid), pred_dow_int),
        ])
        try:
            proba = model.predict_proba(X_pred)
            pred_grid["predicted_risk"] = proba[:, 1] if proba.shape[1] > 1 else proba[:, 0]
        except Exception:
            pred_grid["predicted_risk"] = pred_grid["risk_score"]
    else:
        pred_grid["predicted_risk"] = pred_grid["risk_score"]

    pred_grid = build_place_hotspot_grid(pred_grid, loc)
    pred_grid["risk_level"] = pd.cut(
        pred_grid["predicted_risk"],
        bins=[0, 0.25, 0.50, 0.75, 1.01],
        labels=["Low","Medium","High","Critical"],
    )
    pred_grid = pred_grid.sort_values("predicted_risk", ascending=False)
else:
    pred_grid = pd.DataFrame()

place_tx = get_place_fraud_transactions(
    loc["name"].lower(),
    loc["lat"],
    loc["lon"],
    loc["lat_span"],
    loc["lon_span"],
    tuple(loc.get("sub_areas", [])),
)
place_crimes = build_place_crime_points(crime_df, loc, max_rows=20000) if not crime_df.empty else pd.DataFrame()

# ── KPIs ───────────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
n_critical = int((pred_grid["risk_level"] == "Critical").sum()) if not pred_grid.empty else 0
n_high     = int((pred_grid["risk_level"] == "High").sum())     if not pred_grid.empty else 0
avg_risk   = float(pred_grid["predicted_risk"].mean())          if not pred_grid.empty else 0.0

with c1:
    st.markdown(kpi_card("Critical Zones",  str(n_critical),          icon="🔴", color="#ef4444"), unsafe_allow_html=True)
with c2:
    st.markdown(kpi_card("High-Risk Zones", str(n_high),              icon="🟠", color="#f59e0b"), unsafe_allow_html=True)
with c3:
    st.markdown(kpi_card("Forecast Month",  f"Month {pred_month}",    icon="📅", color="#00d4ff"), unsafe_allow_html=True)
with c4:
    st.markdown(kpi_card("Avg Risk Score",  f"{avg_risk:.3f}",        icon="📊", color="#7c3aed"), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Live status badges
info_row(
    stat_badge("Critical Zones", str(n_critical), "#ef4444"),
    stat_badge("High Risk",      str(n_high),     "#f59e0b"),
    stat_badge("Avg Risk",       f"{avg_risk:.3f}","#7c3aed"),
    stat_badge("Grid Cells",     f"{len(pred_grid):,}" if not pred_grid.empty else "—", "#00d4ff"),
)
tab_map, tab_rank, tab_hist = st.tabs(["🗺️ Hotspot Map", "🏆 Top Risk Zones", "📊 Historical Density"])

with tab_map:
    if not pred_grid.empty:
        st.markdown(chart_box_open(f"Predicted Crime & Fraud Map — {loc['short_name']}", "#ef4444", "🗺️"), unsafe_allow_html=True)
        section_divider(f"PREDICTED CRIME & FRAUD DENSITY MAP — {loc['short_name'].upper()}")
        hover_cols = {
            "lat_bin": True,
            "lon_bin": True,
            "predicted_risk": ":.3f",
            "total_crimes": True,
            "risk_level": True,
        }
        if "area" in pred_grid.columns:
            hover_cols["area"] = True

        if fraud_layer in ("Cash Fraud (CASH_OUT) Only", "Bank Transfer (TRANSFER) Only"):
            fig_density = go.Figure()
            fig_density = add_fraud_markers_to_map(fig_density, place_tx, fraud_layer)
            fig_density.update_layout(
                map=dict(
                    style=map_style,
                    center=dict(lat=loc["lat"], lon=loc["lon"]),
                    zoom=loc["zoom"],
                ),
                paper_bgcolor="#0d1724",
                margin=dict(t=0, r=0, b=0, l=0),
                height=500,
                legend=dict(
                    bgcolor="rgba(10,14,26,0.8)",
                    font=dict(color="#e8eaf6"),
                    x=0.01,
                    y=0.99,
                ),
            )
        else:
            fig_density = px.scatter_map(
                pred_grid.head(3000),
                lat="lat_bin", lon="lon_bin",
                color="predicted_risk", size="total_crimes", size_max=18,
                zoom=loc["zoom"], center={"lat": loc["lat"], "lon": loc["lon"]},
                map_style=map_style,
                color_continuous_scale=["#10b981","#f59e0b","#ef4444"],
                opacity=0.65,
                hover_data=hover_cols,
                labels={"predicted_risk":"Risk Score","total_crimes":"Historical Crimes","area":"Zone"},
            )
            fig_density = add_fraud_markers_to_map(fig_density, place_tx, fraud_layer)
            fig_density.update_layout(
                paper_bgcolor="#0d1724", margin=dict(t=0,r=0,b=0,l=0), height=500,
                coloraxis_colorbar=dict(
                    title=dict(text="Risk", font=dict(color="#8892b0")),
                    tickfont=dict(color="#e8eaf6"),
                    bgcolor="#0d1724", bordercolor="#1a2535",
                ),
                legend=dict(
                    bgcolor="rgba(10,14,26,0.8)",
                    font=dict(color="#e8eaf6"),
                    x=0.01,
                    y=0.99,
                ),
            )
        st.plotly_chart(fig_density, use_container_width=True, config=PLOTLY_MAP_CONFIG)
        st.markdown(chart_box_close(), unsafe_allow_html=True)

        render_place_fraud_results(loc, place_tx, fraud_layer)

        if show_pydeck and not place_crimes.empty:
            st.markdown(chart_box_open(f"3-D Hex Layer — {loc['short_name']}", "#7c3aed", "🧊"), unsafe_allow_html=True)
            section_divider(f"3-D HEX LAYER (PyDeck) — {loc['short_name'].upper()}")
            map_data = (place_crimes.dropna(subset=["latitude","longitude"])
                        [["latitude","longitude"]].head(50000)
                        .rename(columns={"latitude":"lat","longitude":"lon"}))
            hex_radius = max(120, min(25000, int(loc["lat_span"] * 2200)))
            hex_layer = pdk.Layer(
                "HexagonLayer", data=map_data,
                get_position=["lon","lat"], radius=hex_radius,
                elevation_scale=4, elevation_range=[0, 1000],
                extruded=True, pickable=True, auto_highlight=True,
                color_range=[
                    [16,185,129,180],[245,158,11,200],
                    [239,68,68,220],[185,28,28,255],
                ],
            )
            view_state = pdk.ViewState(
                latitude=loc["lat"], longitude=loc["lon"],
                zoom=min(loc["zoom"], 13.0), pitch=45, bearing=-15,
            )
            st.pydeck_chart(pdk.Deck(
                layers=[hex_layer], initial_view_state=view_state,
                map_provider="carto",
                map_style=PYDECK_STYLE_MAP.get(map_style, "dark"),
                tooltip={"text":"Crimes: {elevationValue}"},
            ), use_container_width=True)
            st.markdown(chart_box_close(), unsafe_allow_html=True)
    else:
        st.info("Train models first to see the prediction map.")

with tab_rank:
    st.markdown(chart_box_open(f"Top {top_n} High-Risk Zones — {loc['short_name']}", "#ef4444", "🏆"), unsafe_allow_html=True)
    section_divider(f"TOP {top_n} HIGH-RISK ZONES — {loc['short_name'].upper()}")
    if not pred_grid.empty:
        rank_cols = (["area"] if "area" in pred_grid.columns else []) + [
            "lat_bin", "lon_bin", "predicted_risk", "total_crimes", "violent_crimes", "risk_level"
        ]
        top_zones = pred_grid.head(top_n)[rank_cols].copy()
        top_zones.index = range(1, len(top_zones)+1)
        top_zones.columns = (["Area / Zone"] if "area" in pred_grid.columns else []) + [
            "Latitude", "Longitude", "Risk Score", "Historical Crimes", "Violent Crimes", "Risk Level"
        ]
        top_zones["Risk Score"] = top_zones["Risk Score"].round(4)

        def color_risk(val):
            m = {"Critical":"background-color:#ef444430;color:#ef4444",
                 "High":    "background-color:#f59e0b30;color:#f59e0b",
                 "Medium":  "background-color:#00d4ff20;color:#00d4ff",
                 "Low":     "background-color:#10b98120;color:#10b981"}
            return m.get(str(val), "")

        st.dataframe(top_zones.style.map(color_risk, subset=["Risk Level"]),
                     use_container_width=True, height=400)

        fig_rank = px.bar(top_zones.reset_index(), x="Risk Score", y="index",
                          orientation="h", color="Risk Score",
                          color_continuous_scale=["#10b981","#f59e0b","#ef4444"])
        fig_rank.update_coloraxes(showscale=False)
        fig_rank.update_layout(**cyber_layout(
            height=300,
            title=dict(text=f"Risk Score Ranking — {loc['short_name']}", font=dict(size=13,color="#8892b0")),
            yaxis_title="Zone Rank", xaxis_title="Predicted Risk Score",
        ))
        st.plotly_chart(fig_rank, use_container_width=True)
        st.markdown(chart_box_close(), unsafe_allow_html=True)

with tab_hist:
    st.markdown(chart_box_open(f"Historical Crime Density — {loc['short_name']}", "#00d4ff", "📊"), unsafe_allow_html=True)
    section_divider(f"HISTORICAL CRIME DENSITY — {loc['short_name'].upper()}")
    if not place_crimes.empty:
        yr_sel  = st.selectbox("Select Year", sorted(place_crimes["year"].unique(), reverse=True))
        yr_data = place_crimes[place_crimes["year"]==yr_sel].dropna(subset=["latitude","longitude"])
        if len(yr_data):
            fig_hist = px.density_map(
                yr_data.head(20000), lat="latitude", lon="longitude",
                radius=15, zoom=loc["zoom"], center={"lat": loc["lat"], "lon": loc["lon"]},
                map_style=map_style, color_continuous_scale="Inferno", opacity=0.75,
            )
            fig_hist.update_layout(paper_bgcolor="#0d1724",
                                   margin=dict(t=0,r=0,b=0,l=0), height=460,
                                   coloraxis_showscale=False)
            st.plotly_chart(fig_hist, use_container_width=True, config=PLOTLY_MAP_CONFIG)
