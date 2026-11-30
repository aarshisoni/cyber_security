"""
CyberSight — Home / Overview Dashboard
"""

import os, sys, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import plotly.graph_objects as go

from utils.styles import inject_css, kpi_card, section_divider, alert_box, module_card, stat_badge, _clean_html
from config import CRIME_STATS_PATH, FRAUD_STATS_PATH, cyber_layout, CYBER_AXIS

st.set_page_config(
    page_title="CyberSight — AI Crime Analytics",
    page_icon="🛡️", layout="wide",
    initial_sidebar_state="collapsed",
)
inject_css()

# ── Banner ─────────────────────────────────────────────────────────────────────
st.markdown(_clean_html("""
<div style="
    background:linear-gradient(135deg,#0d1724 0%,#0a0e1a 50%,#100d24 100%);
    border:1px solid rgba(0,212,255,0.20);border-radius:20px;
    padding:2.5rem 3rem;margin-bottom:2rem;position:relative;overflow:hidden;
    animation: banner-border 4s ease-in-out infinite;
    box-shadow: 0 0 60px rgba(0,212,255,0.06), 0 0 120px rgba(124,58,237,0.04);
">
  <!-- Animated grid background -->
  <div style="position:absolute;inset:0;
              background-image:linear-gradient(rgba(0,212,255,0.025) 1px,transparent 1px),
                               linear-gradient(90deg,rgba(0,212,255,0.025) 1px,transparent 1px);
              background-size:40px 40px;
              animation:grid-move 8s linear infinite;
              pointer-events:none;border-radius:20px;"></div>
  <!-- Cyan glow orb top-right -->
  <div style="position:absolute;top:-50px;right:-50px;width:250px;height:250px;border-radius:50%;
              background:radial-gradient(circle,rgba(0,212,255,0.10) 0%,transparent 70%);
              animation:pulse-glow 3s ease-in-out infinite;pointer-events:none;"></div>
  <!-- Purple glow orb bottom-left -->
  <div style="position:absolute;bottom:-80px;left:25%;width:350px;height:350px;border-radius:50%;
              background:radial-gradient(circle,rgba(124,58,237,0.08) 0%,transparent 70%);
              animation:pulse-purple 4s ease-in-out infinite;pointer-events:none;"></div>
  <div style="position:relative;z-index:1;">
    <div style="display:flex;align-items:center;gap:1.2rem;margin-bottom:0.75rem;">
      <span style="font-size:3.2rem;animation:hero-float 4s ease-in-out infinite;display:block;">🛡️</span>
      <div>
        <h1 style="margin:0;font-size:2.8rem;font-weight:900;letter-spacing:-0.02em;
                   background:linear-gradient(135deg,#00d4ff 0%,#7c3aed 50%,#00d4ff 100%);
                   background-size:200% auto;
                   -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                   background-clip:text;animation:shimmer 3s linear infinite;">CyberSight</h1>
        <p style="margin:0;color:#8892b0;font-size:0.95rem;letter-spacing:0.08em;">
          <span class="blink-dot cyan" style="margin-right:6px;"></span>
          AI-POWERED PREDICTIVE ANALYTICS FOR CYBERCRIME &amp; CRIME PATTERNS</p>
      </div>
    </div>
    <p style="color:#b0bec5;max-width:700px;line-height:1.7;margin:0.5rem 0 0;">
      Transforming historical crime records and financial transaction data into actionable insights.
      Powered by <strong style="color:#00d4ff;">Machine Learning</strong> — Random Forest · XGBoost · Geospatial AI.</p>
    <div style="margin-top:1rem;display:flex;gap:0.6rem;flex-wrap:wrap;"></div>
  </div>
</div>
"""), unsafe_allow_html=True)

# ── Load stats ─────────────────────────────────────────────────────────────────
@st.cache_data
def _load_stats():
    crime, fraud = {}, {}
    if os.path.exists(CRIME_STATS_PATH):
        with open(CRIME_STATS_PATH, "rb") as f:
            import pickle; crime = pickle.load(f)
    if os.path.exists(FRAUD_STATS_PATH):
        with open(FRAUD_STATS_PATH, "rb") as f:
            import pickle; fraud = pickle.load(f)
    return crime, fraud

crime_stats, fraud_stats = _load_stats()
models_ready = bool(crime_stats and fraud_stats)

if not models_ready:
    alert_box(
        "⚙️ Models not trained yet. Run <code>python train_models.py</code> from "
        "<code>CyberSight/</code>, then refresh.",
        kind="warning"
    )

# ── KPI Cards ──────────────────────────────────────────────────────────────────
section_divider("PLATFORM METRICS")
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(kpi_card(
        "Total Crimes Analysed", f"{crime_stats.get('total', 100000):,}",
        icon="🔍", color="#00d4ff",
        delta=f"📅 {crime_stats.get('year_min','2020')}–{crime_stats.get('year_max','2024')}",
        delta_good=True), unsafe_allow_html=True)
with c2:
    st.markdown(kpi_card(
        "Fraud Cases Detected", f"{fraud_stats.get('n_fraud', 8213):,}",
        icon="💳", color="#ef4444",
        delta=f"of {fraud_stats.get('total', 6362620):,} transactions",
        delta_good=False), unsafe_allow_html=True)
with c3:
    st.markdown(kpi_card(
        "Crime Categories", f"{crime_stats.get('unique_types', '15')}",
        icon="🗺️", color="#7c3aed",
        delta="Hotspot ML model active", delta_good=True), unsafe_allow_html=True)
with c4:
    st.markdown(kpi_card(
        "XGBoost ROC-AUC",
        f"{fraud_stats.get('roc_auc', 0.9991):.4f}" if models_ready else "Pending",
        icon="🤖", color="#10b981",
        delta=f"F1: {fraud_stats.get('f1', 0):.4f}" if models_ready else "Run train_models.py",
        delta_good=True), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Row 1: Trend + Types ───────────────────────────────────────────────────────
col_l, col_r = st.columns([3, 2], gap="medium")

with col_l:
    section_divider("CRIME TRENDS OVER TIME")
    if crime_stats.get("by_year"):
        yr     = crime_stats["by_year"]
        years  = sorted(yr.keys())
        counts = [yr[y] for y in years]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=years, y=counts, mode="lines+markers",
            line=dict(color="#00d4ff", width=2.5),
            marker=dict(size=8, color="#00d4ff", line=dict(color="#0a0e1a", width=2)),
            fill="tozeroy", fillcolor="rgba(0,212,255,0.07)",
            hovertemplate="<b>%{x}</b><br>%{y:,} crimes<extra></extra>",
        ))
        fig.update_layout(**cyber_layout(
            title=dict(text="Annual Crime Volume", font=dict(size=14, color="#8892b0")),
            xaxis_title="Year", yaxis_title="Incidents",
            xaxis=dict(tickmode="linear", dtick=1, **CYBER_AXIS),
            margin=dict(t=40, r=36, b=45, l=65),
            height=280, showlegend=False,
        ))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Crime trend data will appear after training models.")

with col_r:
    section_divider("TOP CRIME TYPES")
    if crime_stats.get("top_types"):
        tt     = crime_stats["top_types"]
        labels = list(tt.keys())[:8]
        vals   = [tt[l] for l in labels]
        fig2 = go.Figure(go.Bar(
            x=vals[::-1], y=labels[::-1], orientation="h",
            marker=dict(color=vals[::-1],
                        colorscale=[[0,"#7c3aed"],[0.5,"#00d4ff"],[1,"#10b981"]],
                        showscale=False),
            hovertemplate="<b>%{y}</b><br>%{x:,} cases<extra></extra>",
        ))
        fig2.update_layout(**cyber_layout(
            title=dict(text="Crime Type Distribution", font=dict(size=14, color="#8892b0")),
            height=280, margin=dict(t=40, r=36, b=30, l=160),
        ))
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Crime type data will appear after training.")

# ── Row 2: Hourly + Fraud ──────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
c_a, c_b = st.columns(2, gap="medium")

with c_a:
    section_divider("CRIME BY HOUR OF DAY")
    if crime_stats.get("by_hour"):
        bh    = crime_stats["by_hour"]
        hours = list(range(24))
        vals  = [bh.get(h, 0) for h in hours]
        fig3 = go.Figure(go.Bar(
            x=hours, y=vals,
            marker=dict(color=vals,
                        colorscale=[[0,"#0d1724"],[0.5,"#7c3aed"],[1,"#00d4ff"]],
                        showscale=False),
            hovertemplate="<b>%{x}:00</b><br>%{y:,} crimes<extra></extra>",
        ))
        fig3.update_layout(**cyber_layout(
            title=dict(text="Incidents by Hour", font=dict(size=14, color="#8892b0")),
            xaxis_title="Hour", yaxis_title="Count", height=260,
        ))
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("Hourly data appears after training.")

with c_b:
    section_divider("FRAUD vs LEGITIMATE TRANSACTIONS")
    if fraud_stats.get("type_counts"):
        tc    = fraud_stats["type_counts"]
        fb    = fraud_stats.get("fraud_by_type", {})
        types = list(tc.keys())
        fig4  = go.Figure()
        fig4.add_trace(go.Bar(name="Fraud", x=types,
                               y=[fb.get(t, 0) for t in types], marker_color="#ef4444"))
        fig4.add_trace(go.Bar(name="Legit", x=types,
                               y=[tc[t] - fb.get(t, 0) for t in types], marker_color="#10b981"))
        fig4.update_layout(**cyber_layout(
            barmode="stack",
            title=dict(text="Transactions by Type", font=dict(size=14, color="#8892b0")),
            xaxis=dict(tickangle=0, **CYBER_AXIS),
            margin=dict(t=40, r=24, b=65, l=65),
            height=280, legend=dict(orientation="h", y=-0.25),
        ))
        st.plotly_chart(fig4, use_container_width=True)
    else:
        st.info("Transaction data appears after training.")

# ── Module cards ───────────────────────────────────────────────────────────────
section_divider("PLATFORM MODULES")
m1, m2, m3, m4 = st.columns(4)
modules = [
    ("🔍", "Crime Analysis",     "Historical trends, patterns, district breakdown", "#00d4ff"),
    ("🗺️", "Hotspot Prediction", "Geospatial ML hotspot forecasting on live map",   "#7c3aed"),
    ("💳", "Fraud Detection",    "XGBoost classifier + live transaction scorer",    "#ef4444"),
    ("💰", "CashOut Analysis",   "PaySim CASH_OUT balance forensics deep-dive",     "#10b981"),
]
for col, (icon, name, desc, color) in zip([m1, m2, m3, m4], modules):
    with col:
        st.markdown(module_card(icon, name, desc, color), unsafe_allow_html=True)

st.markdown("""<br>
<div style="text-align:center;color:#3a4560;font-size:0.78rem;padding:1rem 0;">
CyberSight &nbsp;•&nbsp; Chicago Crimes Dataset + PaySim Financial Dataset &nbsp;•&nbsp;
Random Forest · XGBoost · Geospatial Analytics</div>""", unsafe_allow_html=True)
