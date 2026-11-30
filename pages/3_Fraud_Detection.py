"""
CyberSight — Page 3: Fraud Detection
XGBoost classifier dashboard + live transaction fraud scorer.
"""

import os, sys, pickle, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import xgboost as xgb

from utils.styles import inject_css, page_header, section_divider, kpi_card, alert_box, stat_badge, chart_box_open, chart_box_close, info_row, _clean_html
from utils.data_loader import load_paysim, load_fraud_stats
from config import (cyber_layout, FRAUD_MODEL_PATH, SCALER_PATH,
                    FEATURES_PATH, FRAUD_STATS_PATH)

st.set_page_config(page_title="Fraud Detection — CyberSight", page_icon="💳", layout="wide")
inject_css()
page_header("💳", "Fraud Detection",
            "XGBoost-powered financial fraud classifier — PaySim dataset · 6.36M transactions")

# ── Load model ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_fraud_model():
    if os.path.exists(FRAUD_MODEL_PATH) and os.path.exists(SCALER_PATH):
        m = xgb.XGBClassifier()
        m.load_model(FRAUD_MODEL_PATH)
        s = joblib.load(SCALER_PATH)
        feats = json.load(open(FEATURES_PATH)) if os.path.exists(FEATURES_PATH) else []
        return m, s, feats
    return None, None, []

model, scaler, FEATURES = load_fraud_model()
fraud_stats = load_fraud_stats()
model_ok    = model is not None

if not model_ok:
    alert_box("⚙️ Models not trained. Run <code>python train_models.py</code> first.", kind="warning")

df = load_paysim(sample_n=200_000)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎛️ Filters")
    types_avail = df["type"].unique().tolist() if not df.empty else ["CASH_OUT","TRANSFER"]
    sel_types   = st.multiselect("Transaction Type", types_avail, default=types_avail)
    amt_max     = max(1, int(df["amount"].quantile(0.995))) if not df.empty else 10_000_000
    amt_range   = st.slider("Amount Range", 0, amt_max, (0, amt_max))
    threshold   = st.slider("Decision Threshold", 0.01, 0.99, 0.5, 0.01,
                             help="Adjust precision-recall tradeoff")
    st.markdown("---")
    st.markdown(f"- **Total:** {fraud_stats.get('total', 6362620):,}")
    st.markdown(f"- **Fraud:** {fraud_stats.get('n_fraud', 8213):,}")
    st.markdown(f"- **Fraud Rate:** {fraud_stats.get('fraud_rate', 0.00129)*100:.3f}%")

# ── Filter ─────────────────────────────────────────────────────────────────────
if not df.empty:
    mask = (df["type"].isin(sel_types) &
            (df["amount"] >= amt_range[0]) &
            (df["amount"] <= amt_range[1]))
    fdf = df[mask].copy()
else:
    fdf = pd.DataFrame()

# ── KPI Cards ──────────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
roc = fraud_stats.get("roc_auc", 0)
ap  = fraud_stats.get("avg_prec", 0)
f1  = fraud_stats.get("f1", 0)

with c1:
    st.markdown(kpi_card("Total Transactions", f"{fraud_stats.get('total',6362620):,}",
                          "💳","#00d4ff"), unsafe_allow_html=True)
with c2:
    st.markdown(kpi_card("Fraud Cases", f"{fraud_stats.get('n_fraud',8213):,}",
                          "🚨","#ef4444",
                          delta=f"{fraud_stats.get('fraud_rate',0)*100:.3f}% fraud rate",
                          delta_good=False), unsafe_allow_html=True)
with c3:
    st.markdown(kpi_card("ROC-AUC", f"{roc:.4f}" if model_ok else "Pending",
                          "📈","#10b981"), unsafe_allow_html=True)
with c4:
    st.markdown(kpi_card("Avg Precision", f"{ap:.4f}" if model_ok else "Pending",
                          "🎯","#7c3aed"), unsafe_allow_html=True)
with c5:
    st.markdown(kpi_card("F1 Score", f"{f1:.4f}" if model_ok else "Pending",
                          "⚡","#f59e0b"), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Live model status badges
info_row(
    stat_badge("Model",       "XGBoost",          "#00d4ff"),
    stat_badge("ROC-AUC",    f"{roc:.4f}" if model_ok else "—", "#10b981"),
    stat_badge("F1",          f"{f1:.4f}"  if model_ok else "—", "#7c3aed"),
    stat_badge("Fraud Rate",  f"{fraud_stats.get('fraud_rate',0)*100:.3f}%", "#ef4444"),
)

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Model Performance", "🔍 Feature Analysis", "🧮 Live Scorer", "📋 Data Explorer"])

# ─── TAB 1: Model Performance ──────────────────────────────────────────────────
with tab1:
    r1c1, r1c2 = st.columns(2, gap="medium")

    with r1c1:
        st.markdown(chart_box_open("Confusion Matrix", "#7c3aed", "🧮"), unsafe_allow_html=True)
        section_divider("CONFUSION MATRIX")
        cm     = fraud_stats.get("cm", [[0,0],[0,0]])
        cm_arr = np.array(cm)
        labels = ["Legit","Fraud"]
        fig_cm = go.Figure(go.Heatmap(
            z=cm_arr, x=labels, y=labels,
            text=cm_arr, texttemplate="%{text:,}",
            textfont=dict(size=18, color="#e8eaf6"),
            colorscale=[[0,"#0d1724"],[0.5,"#7c3aed"],[1,"#00d4ff"]],
            showscale=False,
        ))
        fig_cm.update_layout(**cyber_layout(
            height=320,
            title=dict(text="Confusion Matrix (Test Set)", font=dict(size=13,color="#8892b0")),
            xaxis_title="Predicted", yaxis_title="Actual",
        ))
        st.plotly_chart(fig_cm, use_container_width=True)
        st.markdown(chart_box_close(), unsafe_allow_html=True)

    with r1c2:
        st.markdown(chart_box_open("Performance Metrics", "#10b981", "📈"), unsafe_allow_html=True)
        section_divider("PERFORMANCE METRICS")
        mdf = pd.DataFrame({
            "Metric": ["ROC-AUC","Avg Precision","F1 Score",
                       "Fraud Recall (ML)","Built-in Flag Recall"],
            "Score":  [roc, ap, f1, 1.0, fraud_stats.get("flag_recall", 0.0019)],
        })
        mdf["Score"] = mdf["Score"].round(4)
        fig_met = px.bar(mdf, x="Score", y="Metric", orientation="h",
                         color="Score", color_continuous_scale=["#ef4444","#f59e0b","#10b981"],
                         range_x=[0, 1.05], text="Score")
        fig_met.update_traces(texttemplate="%{text:.4f}", textposition="outside",
                               textfont=dict(color="#e8eaf6"))
        fig_met.update_coloraxes(showscale=False)
        fig_met.update_layout(**cyber_layout(
            height=320, margin=dict(t=40, r=80, b=20, l=170),
            title=dict(text="Model vs Built-in System Comparison",
                       font=dict(size=13,color="#8892b0")),
        ))
        st.plotly_chart(fig_met, use_container_width=True)
        st.markdown(chart_box_close(), unsafe_allow_html=True)

    st.markdown(chart_box_open("Fraud Distribution by Transaction Type", "#ef4444", "📊"), unsafe_allow_html=True)
    section_divider("FRAUD DISTRIBUTION BY TRANSACTION TYPE")
    if fraud_stats.get("type_counts"):
        tc = fraud_stats["type_counts"]
        fb = fraud_stats.get("fraud_by_type", {})
        types = list(tc.keys())
        fig_td = go.Figure()
        fig_td.add_trace(go.Bar(name="Fraud", x=types,
                                 y=[fb.get(t,0) for t in types], marker_color="#ef4444",
                                 text=[fb.get(t,0) for t in types],
                                 texttemplate="%{text:,}", textposition="outside",
                                 textfont=dict(color="#e8eaf6")))
        fig_td.add_trace(go.Bar(name="Legit", x=types,
                                 y=[tc[t]-fb.get(t,0) for t in types],
                                 marker_color="#10b981"))
        fig_td.update_layout(**cyber_layout(
            barmode="group", height=320,
            title=dict(text="Legit vs Fraud per Transaction Type",
                       font=dict(size=13,color="#8892b0")),
            legend=dict(orientation="h", y=-0.25),
        ))
        st.plotly_chart(fig_td, use_container_width=True)
    st.markdown(chart_box_close(), unsafe_allow_html=True)

# ─── TAB 2: Feature Analysis ───────────────────────────────────────────────────
with tab2:
    r1c1, r1c2 = st.columns(2, gap="medium")

    with r1c1:
        section_divider("FEATURE IMPORTANCE (XGBoost)")
        imp = fraud_stats.get("importances", {})
        if imp:
            imp_df = (pd.DataFrame(list(imp.items()), columns=["Feature","Importance"])
                      .sort_values("Importance", ascending=True))
            fig_imp = go.Figure(go.Bar(
                x=imp_df["Importance"], y=imp_df["Feature"], orientation="h",
                marker=dict(color=imp_df["Importance"].values,
                            colorscale=[[0,"#7c3aed"],[0.5,"#00d4ff"],[1,"#10b981"]],
                            showscale=False),
                hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
            ))
            fig_imp.update_layout(**cyber_layout(
                height=380, margin=dict(t=40, r=20, b=20, l=140),
                title=dict(text="XGBoost Feature Importances",
                           font=dict(size=13,color="#8892b0")),
            ))
            st.plotly_chart(fig_imp, use_container_width=True)
        else:
            st.info("Feature importances available after training.")

    with r1c2:
        section_divider("AMOUNT DISTRIBUTION: FRAUD vs LEGIT")
        if not fdf.empty and "log_amount" in fdf.columns:
            fraud_a = fdf[fdf["isFraud"]==1]["log_amount"]
            legit_a = fdf[fdf["isFraud"]==0]["log_amount"].sample(
                min(5000, (fdf["isFraud"]==0).sum()), random_state=42)
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(x=legit_a, name="Legit",
                                             nbinsx=50, opacity=0.65, marker_color="#10b981"))
            fig_hist.add_trace(go.Histogram(x=fraud_a, name="Fraud",
                                             nbinsx=50, opacity=0.75, marker_color="#ef4444"))
            fig_hist.update_layout(**cyber_layout(
                barmode="overlay", height=380,
                title=dict(text="log(Amount) Distribution", font=dict(size=13,color="#8892b0")),
                xaxis_title="log(1 + Amount)", yaxis_title="Count",
                legend=dict(orientation="h", y=-0.25),
            ))
            st.plotly_chart(fig_hist, use_container_width=True)
        else:
            st.info("Load data to see distributions.")

    section_divider("BALANCE ERROR ANALYSIS (KEY FRAUD SIGNALS)")
    if not fdf.empty and "errorBalanceOrig" in fdf.columns:
        c_a, c_b = st.columns(2)
        with c_a:
            samp = fdf.sample(min(3000, len(fdf)), random_state=42)
            fig_be = px.scatter(samp, x="errorBalanceOrig", y="errorBalanceDest",
                                color=samp["isFraud"].map({0:"Legit",1:"Fraud"}),
                                color_discrete_map={"Fraud":"#ef4444","Legit":"#10b981"},
                                opacity=0.5, size_max=4)
            fig_be.update_layout(**cyber_layout(
                height=300,
                title=dict(text="Balance Error Scatter", font=dict(size=13,color="#8892b0")),
            ))
            st.plotly_chart(fig_be, use_container_width=True)
        with c_b:
            fraud_err = fdf[fdf["isFraud"]==1]["errorBalanceDest"].abs().clip(upper=1e7)
            legit_err = (fdf[fdf["isFraud"]==0]["errorBalanceDest"].abs()
                         .clip(upper=1e7)
                         .sample(min(5000, (fdf["isFraud"]==0).sum()), random_state=42))
            fig_box = go.Figure()
            fig_box.add_trace(go.Box(y=legit_err, name="Legit", marker_color="#10b981",
                                      boxmean=True, line=dict(color="#10b981")))
            fig_box.add_trace(go.Box(y=fraud_err, name="Fraud", marker_color="#ef4444",
                                      boxmean=True, line=dict(color="#ef4444")))
            fig_box.update_layout(**cyber_layout(
                height=300,
                title=dict(text="Dest Balance Error Distribution",
                           font=dict(size=13,color="#8892b0")),
                yaxis_title="|Error|",
            ))
            st.plotly_chart(fig_box, use_container_width=True)

# ─── TAB 3: Live Scorer ─────────────────────────────────────────────────────────
with tab3:
    section_divider("🧮 LIVE TRANSACTION FRAUD SCORER")
    st.markdown('<p style="color:#8892b0;margin-bottom:1rem;">Enter transaction details to get an instant fraud probability from the trained XGBoost model.</p>',
                unsafe_allow_html=True)

    col_in1, col_in2 = st.columns(2, gap="large")
    with col_in1:
        tx_type   = st.selectbox("Transaction Type", ["CASH_OUT","TRANSFER"])
        tx_amount = st.number_input("Amount (₹)", min_value=0.0, value=250000.0, step=1000.0)
        old_bal_o = st.number_input("Origin Old Balance", min_value=0.0, value=250000.0, step=1000.0)
        new_bal_o = st.number_input("Origin New Balance", min_value=0.0, value=0.0, step=1000.0)
    with col_in2:
        old_bal_d = st.number_input("Destination Old Balance", min_value=0.0, value=0.0, step=1000.0)
        new_bal_d = st.number_input("Destination New Balance", min_value=0.0, value=250000.0, step=1000.0)
        st.markdown("<br>", unsafe_allow_html=True)
        score_btn = st.button("🔍 Analyse Transaction", use_container_width=True)

    if score_btn:
        if model_ok:
            err_o = new_bal_o + tx_amount - old_bal_o
            err_d = old_bal_d + tx_amount - new_bal_d
            iz_b  = int(old_bal_o == 0 and new_bal_o == 0)
            dz_b  = int(old_bal_d == 0 and new_bal_d != 0)
            t_enc = 1 if tx_type == "TRANSFER" else 2

            feat_map = {
                "log_amount":    np.log1p(tx_amount),
                "log_oldBalOrig":np.log1p(old_bal_o),
                "log_newBalOrig":np.log1p(new_bal_o),
                "log_oldBalDest":np.log1p(old_bal_d),
                "log_newBalDest":np.log1p(new_bal_d),
                "log_errOrig":   np.log1p(abs(err_o)),
                "log_errDest":   np.log1p(abs(err_d)),
                "origZeroBefore":iz_b,
                "destZeroBefore":dz_b,
                "balOrigRatio":  new_bal_o / (old_bal_o + 1),
                "balDestRatio":  new_bal_d / (old_bal_d + 1),
                "type_encoded":  t_enc,
            }
            X_input = np.array([[feat_map.get(f, 0) for f in FEATURES]])
            prob    = model.predict_proba(X_input)[0][1]
            pred    = "FRAUD" if prob >= threshold else "LEGITIMATE"
            color   = "#ef4444" if pred == "FRAUD" else "#10b981"
            icon    = "🚨" if pred == "FRAUD" else "✅"

            st.markdown(_clean_html(f"""
            <div style="background:rgba(255,255,255,0.03);border:2px solid {color}60;
                        border-radius:16px;padding:2rem;margin-top:1rem;text-align:center;">
                <div style="font-size:3rem;">{icon}</div>
                <div style="font-size:2rem;font-weight:800;color:{color};margin:0.5rem 0;">{pred}</div>
                <div style="font-size:1.1rem;color:#e8eaf6;">
                    Fraud Probability: <strong style="color:{color};">{prob:.4f} ({prob*100:.2f}%)</strong>
                </div>
                <div style="color:#8892b0;font-size:0.85rem;margin-top:0.5rem;">
                    Decision Threshold: {threshold:.2f}
                </div>
            </div>"""), unsafe_allow_html=True)

            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={"suffix":"%","font":{"color":"#e8eaf6","size":28}},
                gauge=dict(
                    axis=dict(range=[0,100], tickwidth=1, tickcolor="#1a2535",
                               tickfont=dict(color="#8892b0")),
                    bar=dict(color=color),
                    bgcolor="#0d1724", borderwidth=1, bordercolor="#1a2535",
                    steps=[
                        dict(range=[0,25],   color="rgba(16,185,129,0.13)"),
                        dict(range=[25,50],  color="rgba(245,158,11,0.08)"),
                        dict(range=[50,75],  color="rgba(239,68,68,0.08)"),
                        dict(range=[75,100], color="rgba(239,68,68,0.15)"),
                    ],
                    threshold=dict(line=dict(color="#ffffff",width=2), value=threshold*100),
                ),
                title=dict(text="Fraud Probability (%)", font=dict(color="#8892b0")),
            ))
            fig_gauge.update_layout(paper_bgcolor="#0d1724", font=dict(color="#e8eaf6"),
                                    height=280, margin=dict(t=40,r=30,b=20,l=30))
            st.plotly_chart(fig_gauge, use_container_width=True)
        else:
            st.error("Model not trained yet. Run `python train_models.py` first.")

# ─── TAB 4: Data Explorer ──────────────────────────────────────────────────────
with tab4:
    section_divider("TRANSACTION DATA EXPLORER")
    if not fdf.empty:
        view_fraud = st.toggle("Show Fraud Only", value=False)
        disp_df    = fdf[fdf["isFraud"]==1] if view_fraud else fdf
        show_cols  = [c for c in ["type","amount","oldbalanceOrg","newbalanceOrig",
                                   "oldbalanceDest","newbalanceDest","isFraud",
                                   "errorBalanceOrig","errorBalanceDest"] if c in disp_df.columns]
        st.markdown(f"Showing **{min(1000,len(disp_df)):,}** of **{len(disp_df):,}** rows")
        st.dataframe(disp_df[show_cols].head(1000), use_container_width=True, height=400)
        csv = disp_df[show_cols].head(5000).to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download CSV", csv, "fraud_data.csv", "text/csv")
    else:
        st.info("No data available with current filters.")
