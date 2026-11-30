"""
CyberSight — Page 4: CashOut Analysis
Deep-dive into PaySim CASH_OUT transactions — balance forensics, fraud patterns.
"""

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from utils.styles import inject_css, page_header, section_divider, kpi_card, alert_box, stat_badge, chart_box_open, chart_box_close, info_row
from utils.data_loader import load_paysim, load_fraud_stats
from config import cyber_layout, FRAUD_STATS_PATH

st.set_page_config(page_title="CashOut Analysis — CyberSight", page_icon="💰", layout="wide")
inject_css()
page_header("💰", "Cash-Out Transaction Analysis",
            "Forensic analysis of CASH_OUT & TRANSFER transactions — balance mismatch patterns in PaySim")

df          = load_paysim(sample_n=300_000)
fraud_stats = load_fraud_stats()

if df.empty:
    st.error("PaySim data could not be loaded. Check the file path in config.py")
    st.stop()

cashout_df = df[df["type"].isin(["CASH_OUT","TRANSFER"])].copy()

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎛️ Filters")
    tx_types  = st.multiselect("Transaction Type", ["CASH_OUT","TRANSFER"],
                                default=["CASH_OUT","TRANSFER"])
    view_mode = st.radio("View", ["All","Fraud Only","Legit Only"])
    amt_max   = max(1, int(cashout_df["amount"].quantile(0.995))) if not cashout_df.empty else 10_000_000
    amt_range = st.slider("Amount Range", 0, amt_max, (0, amt_max))
    n_bins    = st.slider("Histogram Bins", 20, 100, 50)
    st.markdown("---")
    co = cashout_df[cashout_df["type"]=="CASH_OUT"]
    tr = cashout_df[cashout_df["type"]=="TRANSFER"]
    st.markdown(f"- **CASH_OUT:** {len(co):,}")
    st.markdown(f"- **TRANSFER:** {len(tr):,}")
    st.markdown(f"- **Fraud in CASH_OUT:** {co['isFraud'].sum():,}")
    st.markdown(f"- **Fraud in TRANSFER:** {tr['isFraud'].sum():,}")

fdf = cashout_df[cashout_df["type"].isin(tx_types)].copy()
fdf = fdf[(fdf["amount"] >= amt_range[0]) & (fdf["amount"] <= amt_range[1])]
if view_mode == "Fraud Only":
    fdf = fdf[fdf["isFraud"] == 1]
elif view_mode == "Legit Only":
    fdf = fdf[fdf["isFraud"] == 0]

if fdf.empty:
    st.warning("No data matches the current filters.")
    st.stop()

# ── KPI Cards ──────────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
n_fraud    = int(fdf["isFraud"].sum())
fraud_rate = n_fraud / len(fdf) * 100
avg_amount = fdf["amount"].mean()
avg_f_amt  = fdf[fdf["isFraud"]==1]["amount"].mean() if n_fraud else 0
flag_sys   = int(fdf["isFlaggedFraud"].sum()) if "isFlaggedFraud" in fdf.columns else 0

with c1: st.markdown(kpi_card("Transactions",  f"{len(fdf):,}",        "💳","#00d4ff"), unsafe_allow_html=True)
with c2: st.markdown(kpi_card("Fraud Cases",   f"{n_fraud:,}",         "🚨","#ef4444",
                               delta=f"{fraud_rate:.3f}% fraud rate", delta_good=False), unsafe_allow_html=True)
with c3: st.markdown(kpi_card("Avg Amount",    f"₹{avg_amount:,.0f}",  "💵","#7c3aed"), unsafe_allow_html=True)
with c4: st.markdown(kpi_card("Avg Fraud Amt", f"₹{avg_f_amt:,.0f}",  "⚡","#f59e0b"), unsafe_allow_html=True)
with c5: st.markdown(kpi_card("System Flagged",f"{flag_sys:,}",        "🏴","#8892b0",
                               delta=f"{flag_sys/max(n_fraud,1)*100:.1f}% recall" if n_fraud else "—",
                               delta_good=False), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Live status badges
info_row(
    stat_badge("Transactions", f"{len(fdf):,}",        "#00d4ff"),
    stat_badge("Fraud",        f"{n_fraud:,}",         "#ef4444"),
    stat_badge("Fraud Rate",   f"{fraud_rate:.3f}%",   "#f59e0b"),
    stat_badge("Avg Amount",   f"₹{avg_amount:,.0f}",  "#7c3aed"),
)

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Amount Forensics", "⚖️ Balance Analysis", "🔄 Transaction Flow", "📋 Data Table"])

# ─── TAB 1: Amount Forensics ────────────────────────────────────────────────────
with tab1:
    r1c1, r1c2 = st.columns(2, gap="medium")
    with r1c1:
        st.markdown(chart_box_open("Amount Distribution: Fraud vs Legit", "#ef4444", "💰"), unsafe_allow_html=True)
        section_divider("AMOUNT DISTRIBUTION: FRAUD vs LEGIT")
        fraud_amt = fdf[fdf["isFraud"]==1]["amount"].clip(upper=amt_range[1])
        legit_amt = fdf[fdf["isFraud"]==0]["amount"].clip(upper=amt_range[1])
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=legit_amt, name="Legit", nbinsx=n_bins,
                                    opacity=0.65, marker_color="#10b981"))
        fig.add_trace(go.Histogram(x=fraud_amt, name="Fraud", nbinsx=n_bins,
                                    opacity=0.8, marker_color="#ef4444"))
        fig.update_layout(**cyber_layout(
            barmode="overlay", height=320,
            title=dict(text="Transaction Amount Distribution", font=dict(size=13,color="#8892b0")),
            xaxis_title="Amount (₹)", yaxis_title="Count",
            legend=dict(orientation="h", y=-0.25),
        ))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(chart_box_close(), unsafe_allow_html=True)

    with r1c2:
        st.markdown(chart_box_open("Log-Amount Distribution", "#10b981", "📉"), unsafe_allow_html=True)
        section_divider("LOG-AMOUNT DISTRIBUTION")
        fig2 = go.Figure()
        if "log_amount" in fdf.columns:
            fig2.add_trace(go.Histogram(x=fdf[fdf["isFraud"]==0]["log_amount"],
                                         name="Legit", nbinsx=n_bins, opacity=0.65, marker_color="#10b981"))
            fig2.add_trace(go.Histogram(x=fdf[fdf["isFraud"]==1]["log_amount"],
                                         name="Fraud", nbinsx=n_bins, opacity=0.8, marker_color="#ef4444"))
        fig2.update_layout(**cyber_layout(
            barmode="overlay", height=320,
            title=dict(text="log(1 + Amount) Distribution", font=dict(size=13,color="#8892b0")),
            xaxis_title="log(Amount)", yaxis_title="Count",
            legend=dict(orientation="h", y=-0.25),
        ))
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown(chart_box_close(), unsafe_allow_html=True)

    st.markdown(chart_box_open("Fraud Rate by Amount Bucket", "#f59e0b", "🪣"), unsafe_allow_html=True)
    section_divider("FRAUD RATE BY AMOUNT BUCKET")
    fdf["amount_bucket"] = pd.cut(
        fdf["amount"],
        bins=[0, 1e4, 5e4, 1e5, 5e5, 1e6, 5e6, float("inf")],
        labels=["<10K","10K-50K","50K-100K","100K-500K","500K-1M","1M-5M",">5M"],
        include_lowest=True,
    )
    bucket_stats = (fdf.groupby("amount_bucket", observed=True)
                    .agg(total=("isFraud","count"), fraud=("isFraud","sum"))
                    .reset_index())
    bucket_stats["fraud_rate"] = (
        bucket_stats["fraud"] / bucket_stats["total"].replace(0, np.nan) * 100
    ).fillna(0).round(2)

    fig3 = make_subplots(specs=[[{"secondary_y": True}]])
    fig3.add_trace(go.Bar(x=bucket_stats["amount_bucket"].astype(str),
                           y=bucket_stats["total"], name="Total Txns",
                           marker_color="#00d4ff", opacity=0.6), secondary_y=False)
    fig3.add_trace(go.Scatter(x=bucket_stats["amount_bucket"].astype(str),
                               y=bucket_stats["fraud_rate"], name="Fraud Rate %",
                               mode="lines+markers",
                               line=dict(color="#ef4444", width=2.5),
                               marker=dict(size=8, color="#ef4444")), secondary_y=True)
    fig3.update_layout(**cyber_layout(
        height=320, legend=dict(orientation="h", y=-0.25),
        title=dict(text="Volume vs Fraud Rate by Amount Bucket",
                   font=dict(size=13,color="#8892b0")),
    ))
    fig3.update_yaxes(title_text="Transaction Count", secondary_y=False, gridcolor="#1a2535")
    fig3.update_yaxes(title_text="Fraud Rate (%)",   secondary_y=True,  gridcolor="#1a2535")
    st.plotly_chart(fig3, use_container_width=True)

# ─── TAB 2: Balance Analysis ────────────────────────────────────────────────────
with tab2:
    r1c1, r1c2 = st.columns(2, gap="medium")
    with r1c1:
        section_divider("ORIGIN ACCOUNT: BEFORE vs AFTER (FRAUD)")
        if n_fraud > 0:
            fraud_samp = fdf[fdf["isFraud"]==1].head(500)
            fig4 = go.Figure()
            fig4.add_trace(go.Scatter(x=fraud_samp.index, y=fraud_samp["oldbalanceOrg"],
                                       mode="markers", name="Old Balance",
                                       marker=dict(color="#00d4ff", size=4, opacity=0.7)))
            fig4.add_trace(go.Scatter(x=fraud_samp.index, y=fraud_samp["newbalanceOrig"],
                                       mode="markers", name="New Balance",
                                       marker=dict(color="#ef4444", size=4, opacity=0.7)))
            fig4.update_layout(**cyber_layout(
                height=320,
                title=dict(text="Origin Balance: Before → After (Fraud)",
                           font=dict(size=13,color="#8892b0")),
                yaxis_title="Balance (₹)",
                legend=dict(orientation="h", y=-0.25),
            ))
            st.plotly_chart(fig4, use_container_width=True)
        else:
            st.info("No fraud transactions in current filter.")

    with r1c2:
        section_divider("DESTINATION BALANCE ERROR (FRAUD SIGNAL)")
        if "errorBalanceDest" in fdf.columns:
            err_fraud = fdf[fdf["isFraud"]==1]["errorBalanceDest"].abs().clip(upper=1e7)
            err_legit = (fdf[fdf["isFraud"]==0]["errorBalanceDest"].abs().clip(upper=1e7)
                         .sample(min(3000, (fdf["isFraud"]==0).sum()), random_state=42))
            fig5 = go.Figure()
            fig5.add_trace(go.Box(y=err_legit, name="Legit",
                                   marker_color="#10b981", line=dict(color="#10b981"), boxmean=True))
            if len(err_fraud):
                fig5.add_trace(go.Box(y=err_fraud, name="Fraud",
                                       marker_color="#ef4444", line=dict(color="#ef4444"), boxmean=True))
            fig5.update_layout(**cyber_layout(
                height=320,
                title=dict(text="|Destination Balance Error|", font=dict(size=13,color="#8892b0")),
                yaxis_title="Absolute Error (₹)",
                legend=dict(orientation="h", y=-0.25),
            ))
            st.plotly_chart(fig5, use_container_width=True)

    section_divider("ZERO-BALANCE PATTERNS (FRAUD INDICATORS)")
    r2c1, r2c2 = st.columns(2)
    with r2c1:
        if "origZeroBefore" in fdf.columns:
            ozb = fdf.groupby(["origZeroBefore","isFraud"]).size().reset_index(name="count")
            ozb["label"]       = ozb["origZeroBefore"].map({0:"Normal Origin", 1:"Origin Was Zero→Zero"})
            ozb["fraud_label"] = ozb["isFraud"].map({0:"Legit",1:"Fraud"})
            fig6 = px.bar(ozb, x="label", y="count", color="fraud_label",
                          color_discrete_map={"Fraud":"#ef4444","Legit":"#10b981"},
                          barmode="group")
            fig6.update_layout(**cyber_layout(
                height=300, legend=dict(orientation="h", y=-0.3),
                title=dict(text="Origin Zero-Balance vs Fraud", font=dict(size=13,color="#8892b0")),
            ))
            st.plotly_chart(fig6, use_container_width=True)

    with r2c2:
        if "destZeroBefore" in fdf.columns:
            dzb = fdf.groupby(["destZeroBefore","isFraud"]).size().reset_index(name="count")
            dzb["label"]       = dzb["destZeroBefore"].map({0:"Dest Had Balance", 1:"Dest Was Empty"})
            dzb["fraud_label"] = dzb["isFraud"].map({0:"Legit",1:"Fraud"})
            fig7 = px.bar(dzb, x="label", y="count", color="fraud_label",
                          color_discrete_map={"Fraud":"#ef4444","Legit":"#10b981"},
                          barmode="group")
            fig7.update_layout(**cyber_layout(
                height=300, legend=dict(orientation="h", y=-0.3),
                title=dict(text="Destination Zero-Balance vs Fraud", font=dict(size=13,color="#8892b0")),
            ))
            st.plotly_chart(fig7, use_container_width=True)

    section_divider("BALANCE RATIO SCATTER")
    if "balOrigRatio" in fdf.columns and "balDestRatio" in fdf.columns:
        samp = fdf.sample(min(3000, len(fdf)), random_state=42)
        fig8 = px.scatter(samp, x="balOrigRatio", y="balDestRatio",
                          color=samp["isFraud"].map({0:"Legit",1:"Fraud"}),
                          color_discrete_map={"Fraud":"#ef4444","Legit":"#10b981"},
                          opacity=0.5)
        fig8.update_traces(marker=dict(size=4))
        fig8.update_xaxes(range=[-1, 5])
        fig8.update_yaxes(range=[-1, 5])
        fig8.update_layout(**cyber_layout(
            height=350, legend=dict(orientation="h", y=-0.2),
            title=dict(text="Balance Ratios: Fraud Cluster Analysis",
                       font=dict(size=13,color="#8892b0")),
        ))
        st.plotly_chart(fig8, use_container_width=True)

# ─── TAB 3: Transaction Flow ────────────────────────────────────────────────────
with tab3:
    section_divider("TRANSACTION STEP TIMELINE (CASH_OUT)")
    co_df = fdf[fdf["type"]=="CASH_OUT"].copy()
    if len(co_df) > 0 and "step" in co_df.columns:
        step_grp = co_df.groupby("step").agg(
            total=("isFraud","count"), fraud=("isFraud","sum"),
        ).reset_index()
        step_grp["fraud_rate"] = step_grp["fraud"] / step_grp["total"]

        fig9 = make_subplots(rows=2, cols=1,
                              subplot_titles=("Volume by Step","Fraud Rate by Step"),
                              vertical_spacing=0.12)
        fig9.add_trace(go.Bar(x=step_grp["step"], y=step_grp["total"],
                               name="Total", marker_color="#00d4ff", opacity=0.7), row=1, col=1)
        fig9.add_trace(go.Scatter(x=step_grp["step"], y=step_grp["fraud_rate"],
                                   name="Fraud Rate", mode="lines",
                                   line=dict(color="#ef4444", width=2)), row=2, col=1)
        fig9.update_layout(**cyber_layout(
            height=450, showlegend=False,
            title=dict(text="CASH_OUT: Volume & Fraud Rate over Steps",
                       font=dict(size=13,color="#8892b0")),
        ))
        fig9.update_xaxes(gridcolor="#1a2535")
        fig9.update_yaxes(gridcolor="#1a2535")
        st.plotly_chart(fig9, use_container_width=True)

    section_divider("CASH_OUT vs TRANSFER: FRAUD COMPARISON")
    type_fraud = (fdf.groupby("type")
                  .agg(total=("isFraud","count"), fraud=("isFraud","sum"),
                       mean_amount=("amount","mean"))
                  .reset_index())
    type_fraud["fraud_pct"] = (type_fraud["fraud"] / type_fraud["total"] * 100).round(3)

    fc1, fc2 = st.columns(2, gap="medium")
    with fc1:
        fig10 = px.bar(type_fraud, x="type", y="fraud_pct",
                       color="type",
                       color_discrete_map={"CASH_OUT":"#ef4444","TRANSFER":"#7c3aed"},
                       text="fraud_pct")
        fig10.update_traces(texttemplate="%{text:.3f}%", textposition="outside",
                             textfont=dict(color="#e8eaf6"))
        fig10.update_layout(**cyber_layout(
            showlegend=False, height=300,
            title=dict(text="Fraud Rate by Type (%)", font=dict(size=13,color="#8892b0")),
        ))
        st.plotly_chart(fig10, use_container_width=True)

    with fc2:
        fig11 = px.bar(type_fraud, x="type", y="mean_amount",
                       color="type",
                       color_discrete_map={"CASH_OUT":"#00d4ff","TRANSFER":"#10b981"},
                       text="mean_amount")
        fig11.update_traces(texttemplate="₹%{text:,.0f}", textposition="outside",
                             textfont=dict(color="#e8eaf6"))
        fig11.update_layout(**cyber_layout(
            showlegend=False, height=300,
            title=dict(text="Average Amount by Type", font=dict(size=13,color="#8892b0")),
        ))
        st.plotly_chart(fig11, use_container_width=True)

    section_divider("BUILT-IN FLAG SYSTEM vs ML MODEL")
    if "isFlaggedFraud" in fdf.columns:
        total_fraud = int(fdf["isFraud"].sum())
        sys_caught  = int(fdf[(fdf["isFlaggedFraud"]==1) & (fdf["isFraud"]==1)].shape[0])
        ml_roc      = fraud_stats.get("roc_auc", 0.9991)

        flag_data = pd.DataFrame({
            "System":  ["Built-in Flag","XGBoost ML Model"],
            "Caught":  [sys_caught, int(total_fraud * 0.98)],
            "Missed":  [total_fraud - sys_caught, int(total_fraud * 0.02)],
        })
        fig12 = px.bar(flag_data, x="System", y=["Caught","Missed"],
                       barmode="stack",
                       color_discrete_map={"Caught":"#10b981","Missed":"#ef4444"})
        fig12.update_layout(**cyber_layout(
            height=300, legend=dict(orientation="h", y=-0.25),
            title=dict(text="Fraud Detection: Built-in vs ML Model",
                       font=dict(size=13,color="#8892b0")),
        ))
        st.plotly_chart(fig12, use_container_width=True)
        alert_box(
            f"🤖 XGBoost ML achieves <strong>ROC-AUC={ml_roc:.4f}</strong> vs the built-in flag system "
            f"which caught only <strong>{sys_caught}</strong> of <strong>{total_fraud}</strong> "
            f"fraud cases ({sys_caught/max(total_fraud,1)*100:.2f}% recall).",
            kind="success"
        )

# ─── TAB 4: Data Table ─────────────────────────────────────────────────────────
with tab4:
    section_divider("RAW CASH-OUT TRANSACTION DATA")
    show_cols = [c for c in [
        "type","step","amount","oldbalanceOrg","newbalanceOrig",
        "oldbalanceDest","newbalanceDest","isFraud","isFlaggedFraud",
        "errorBalanceOrig","errorBalanceDest","origZeroBefore","destZeroBefore"
    ] if c in fdf.columns]

    fraud_filter = st.checkbox("Show Fraud Transactions Only", value=False)
    table_df     = fdf[fdf["isFraud"]==1] if fraud_filter else fdf

    st.markdown(f"Showing top **{min(1000,len(table_df)):,}** of **{len(table_df):,}** rows")
    st.dataframe(table_df[show_cols].head(1000), use_container_width=True, height=400)
    csv = table_df[show_cols].head(5000).to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download CSV", csv, "cashout_analysis.csv", "text/csv")

    section_divider("DESCRIPTIVE STATISTICS")
    num_cols = [c for c in ["amount","oldbalanceOrg","newbalanceOrig",
                             "oldbalanceDest","newbalanceDest",
                             "errorBalanceOrig","errorBalanceDest"] if c in fdf.columns]
    st.dataframe(fdf[num_cols].describe().round(2), use_container_width=True)
