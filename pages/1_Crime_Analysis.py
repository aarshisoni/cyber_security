"""
CyberSight — Page 1: Crime Analysis
"""

import os, sys, pickle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from utils.styles import inject_css, page_header, section_divider, kpi_card, stat_badge, chart_box_open, chart_box_close, info_row
from utils.data_loader import load_chicago_crimes, load_crime_stats
from utils.geo_search import (
    PLOTLY_MAP_CONFIG,
    add_fraud_markers_to_map,
    build_place_crime_points,
    get_place_fraud_transactions,
    render_location_search_bar,
    render_place_fraud_results,
)
from config import cyber_layout, CYBER_AXIS

st.set_page_config(page_title="Crime Analysis — CyberSight", page_icon="🔍", layout="wide")
inject_css()
page_header("🔍", "Crime Analysis",
            "Historical crime trends, patterns & geographic breakdown — Chicago 2020–2024")

df       = load_chicago_crimes()
cr_stats = load_crime_stats()

if df.empty:
    st.error("Chicago crime data could not be loaded.")
    st.stop()

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎛️ Filters")
    years_avail = sorted(df["year"].dropna().unique().astype(int).tolist())
    sel_years   = st.multiselect("Year", years_avail, default=years_avail[-3:])
    all_types   = sorted(df["primary_type"].dropna().unique().tolist())
    sel_types   = st.multiselect("Crime Type", all_types, default=all_types[:5])
    max_rows    = st.slider("Max map points", 1000, 20000, 5000, step=1000)
    st.markdown("---")
    st.markdown("### ℹ️ Dataset Info")
    st.markdown(f"- **Total rows:** {len(df):,}")
    st.markdown(f"- **Years:** {df['year'].min():.0f}–{df['year'].max():.0f}")
    st.markdown(f"- **Crime types:** {df['primary_type'].nunique()}")

mask = pd.Series([True] * len(df))
if sel_years:
    mask &= df["year"].isin(sel_years)
if sel_types:
    mask &= df["primary_type"].isin(sel_types)
fdf = df[mask].copy()

if fdf.empty:
    st.warning("No data matches the selected filters.")
    st.stop()

# ── KPIs ───────────────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
arrest_rate  = fdf["arrest"].mean() * 100
violent_rate = fdf["is_violent"].mean() * 100 if "is_violent" in fdf.columns else 0
top_type     = fdf["primary_type"].value_counts().index[0] if len(fdf) else "N/A"

metrics = [
    ("Total Incidents",  f"{len(fdf):,}",        "🔍", "#00d4ff", None, True),
    ("Arrest Rate",      f"{arrest_rate:.1f}%",   "✅", "#10b981", None, True),
    ("Violent Crimes",   f"{violent_rate:.1f}%",  "⚡", "#ef4444", None, False),
    ("Top Crime Type",   top_type[:14],           "📋", "#7c3aed", None, True),
    ("Districts",        f"{fdf['district'].nunique() if 'district' in fdf.columns else '—'}",
                                                  "🏙️","#f59e0b", None, True),
]
for col, (title, val, icon, color, delta, good) in zip([c1,c2,c3,c4,c5], metrics):
    with col:
        st.markdown(kpi_card(title, val, icon=icon, color=color, delta=delta, delta_good=good),
                    unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Live status badges ─────────────────────────────────────────────────────────
info_row(
    stat_badge("Records", f"{len(fdf):,}", "#00d4ff"),
    stat_badge("Arrests", f"{arrest_rate:.1f}%", "#10b981"),
    stat_badge("Violent", f"{violent_rate:.1f}%", "#ef4444"),
    stat_badge("Top Crime", top_type[:18], "#7c3aed"),
)

tab1, tab2, tab3, tab4 = st.tabs(["📈 Trends", "🏙️ Geography", "⏰ Temporal", "📋 Data Table"])

# ─── TAB 1: Trends ──────────────────────────────────────────────────────────────
with tab1:
    r1c1, r1c2 = st.columns(2, gap="medium")

    with r1c1:
        st.markdown(chart_box_open("Monthly Crime Trend", "#00d4ff", "📈"), unsafe_allow_html=True)
        section_divider("MONTHLY CRIME TREND")
        monthly = fdf.copy()
        monthly["ym"] = monthly["date"].dt.to_period("M").astype(str)
        monthly_cnt = monthly.groupby("ym").size().reset_index(name="count").sort_values("ym")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=monthly_cnt["ym"], y=monthly_cnt["count"], mode="lines",
            line=dict(color="#00d4ff", width=2),
            fill="tozeroy", fillcolor="rgba(0,212,255,0.06)",
            hovertemplate="<b>%{x}</b><br>%{y:,} crimes<extra></extra>",
        ))
        fig.update_layout(**cyber_layout(
            height=320,
            title=dict(text="Monthly Crime Incidents", font=dict(size=13, color="#8892b0")),
            xaxis=dict(tickangle=-45, **CYBER_AXIS),
        ))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(chart_box_close(), unsafe_allow_html=True)

    with r1c2:
        st.markdown(chart_box_open("Crime Type Breakdown", "#7c3aed", "🏷️"), unsafe_allow_html=True)
        section_divider("CRIME TYPE BREAKDOWN")
        type_cnt = fdf["primary_type"].value_counts().head(10).reset_index()
        type_cnt.columns = ["type", "count"]
        fig2 = px.bar(type_cnt, x="count", y="type", orientation="h",
                      color="count", color_continuous_scale=["#7c3aed","#00d4ff","#10b981"],
                      labels={"count":"Incidents","type":"Crime Type"})
        fig2.update_coloraxes(showscale=False)
        fig2.update_layout(**cyber_layout(
            height=320, margin=dict(t=40, r=20, b=20, l=170),
            title=dict(text="Top 10 Crime Categories", font=dict(size=13, color="#8892b0")),
        ))
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown(chart_box_close(), unsafe_allow_html=True)

    r2c1, r2c2 = st.columns(2, gap="medium")
    with r2c1:
        st.markdown(chart_box_open("Annual Comparison", "#10b981", "📅"), unsafe_allow_html=True)
        section_divider("ANNUAL COMPARISON")
        yr_type = fdf.groupby(["year","primary_type"]).size().reset_index(name="count")
        top5    = fdf["primary_type"].value_counts().head(5).index.tolist()
        yr_type = yr_type[yr_type["primary_type"].isin(top5)]
        fig3 = px.line(yr_type, x="year", y="count", color="primary_type", markers=True,
                       color_discrete_sequence=["#00d4ff","#7c3aed","#10b981","#f59e0b","#ef4444"])
        fig3.update_layout(**cyber_layout(
            height=300,
            title=dict(text="Top 5 Crime Types by Year", font=dict(size=13, color="#8892b0")),
            xaxis_title="Year", yaxis_title="Incidents",
            legend=dict(orientation="h", y=-0.3),
        ))
        st.plotly_chart(fig3, use_container_width=True)
        st.markdown(chart_box_close(), unsafe_allow_html=True)

    with r2c2:
        st.markdown(chart_box_open("Domestic vs Non-Domestic", "#ef4444", "🏠"), unsafe_allow_html=True)
        section_divider("DOMESTIC vs NON-DOMESTIC")
        if "domestic" in fdf.columns:
            dom = fdf["domestic"].map({True:1, False:0, "true":1, "false":0, 1:1, 0:0}).fillna(0)
            dom_cnt = dom.value_counts().reset_index()
            dom_cnt.columns = ["domestic", "count"]
            dom_cnt["label"] = dom_cnt["domestic"].map({1:"Domestic", 0:"Non-Domestic"})
            fig4 = px.pie(dom_cnt, values="count", names="label", hole=0.5,
                          color_discrete_map={"Domestic":"#ef4444","Non-Domestic":"#00d4ff"})
            fig4.update_traces(textinfo="percent+label", textfont_size=12,
                               marker=dict(line=dict(color="#0a0e1a", width=2)))
            fig4.update_layout(**cyber_layout(
                height=300, showlegend=False,
                title=dict(text="Domestic Incident Share", font=dict(size=13, color="#8892b0")),
            ))
            st.plotly_chart(fig4, use_container_width=True)
        st.markdown(chart_box_close(), unsafe_allow_html=True)

# ─── TAB 2: Geography ──────────────────────────────────────────────────────────
with tab2:
    section_divider("REAL-WORLD LOCATION SEARCH & GEOGRAPHICAL MAP")
    loc, map_style, _style_label, fraud_layer = render_location_search_bar(key_prefix="crime_geo")

    map_df = build_place_crime_points(fdf, loc, max_rows=max_rows)
    place_tx = get_place_fraud_transactions(
        loc["name"].lower(),
        loc["lat"],
        loc["lon"],
        loc["lat_span"],
        loc["lon_span"],
        tuple(loc.get("sub_areas", [])),
    )

    st.markdown(chart_box_open(f"Crime & Fraud Map — {loc['short_name']}", "#00d4ff", "🗺️"), unsafe_allow_html=True)
    section_divider(f"CRIME & FRAUD HOTSPOT MAP — {loc['short_name'].upper()}")
    if len(map_df):
        if fraud_layer in ("Cash Fraud (CASH_OUT) Only", "Bank Transfer (TRANSFER) Only"):
            fig_map = go.Figure()
            fig_map = add_fraud_markers_to_map(fig_map, place_tx, fraud_layer)
            fig_map.update_layout(
                map=dict(
                    style=map_style,
                    center=dict(lat=loc["lat"], lon=loc["lon"]),
                    zoom=loc["zoom"],
                ),
                paper_bgcolor="#0d1724",
                margin=dict(t=0, r=0, b=0, l=0),
                height=520,
                legend=dict(
                    bgcolor="rgba(10,14,26,0.8)",
                    font=dict(color="#e8eaf6"),
                    x=0.01,
                    y=0.99,
                ),
            )
        else:
            fig_map = px.density_map(
                map_df,
                lat="latitude",
                lon="longitude",
                radius=14 if loc["zoom"] >= 10 else 18,
                zoom=loc["zoom"],
                center={"lat": loc["lat"], "lon": loc["lon"]},
                map_style=map_style,
                opacity=0.72,
                color_continuous_scale="Inferno",
            )
            fig_map = add_fraud_markers_to_map(fig_map, place_tx, fraud_layer)
            fig_map.update_layout(
                paper_bgcolor="#0d1724",
                margin=dict(t=0, r=0, b=0, l=0),
                height=520,
                coloraxis_showscale=False,
                legend=dict(
                    bgcolor="rgba(10,14,26,0.8)",
                    font=dict(color="#e8eaf6"),
                    x=0.01,
                    y=0.99,
                ),
            )
        st.plotly_chart(fig_map, use_container_width=True, config=PLOTLY_MAP_CONFIG)
    st.markdown(chart_box_close(), unsafe_allow_html=True)

    render_place_fraud_results(loc, place_tx, fraud_layer)

    if loc.get("is_chicago") and "district" in fdf.columns:
        st.markdown(chart_box_open("Crimes by District", "#10b981", "🏙️"), unsafe_allow_html=True)
        section_divider("CRIMES BY DISTRICT")
        dist_cnt = (fdf.groupby("district")
                    .agg(total=("id","count"), arrests=("arrest","sum"))
                    .reset_index())
        dist_cnt = dist_cnt.sort_values("total", ascending=False).head(15)
        fig5 = go.Figure()
        fig5.add_trace(go.Bar(name="Total", x=dist_cnt["district"],
                               y=dist_cnt["total"], marker_color="#00d4ff", opacity=0.8))
        fig5.add_trace(go.Bar(name="Arrests", x=dist_cnt["district"],
                               y=dist_cnt["arrests"], marker_color="#10b981", opacity=0.8))
        fig5.update_layout(**cyber_layout(
            barmode="overlay", height=320,
            title=dict(text="Top 15 Districts by Crime Volume", font=dict(size=13,color="#8892b0")),
            xaxis_title="District", yaxis_title="Count",
            legend=dict(orientation="h", y=-0.25),
        ))
        st.plotly_chart(fig5, use_container_width=True)
        st.markdown(chart_box_close(), unsafe_allow_html=True)
    elif "area" in map_df.columns:
        st.markdown(chart_box_open(f"Crime Incidents by Zone — {loc['short_name']}", "#10b981", "🏙️"), unsafe_allow_html=True)
        section_divider(f"CRIME INCIDENTS BY ZONE — {loc['short_name'].upper()}")
        area_cnt = (map_df.groupby("area")
                    .agg(total=("id","count"), arrests=("arrest","sum"))
                    .reset_index()
                    .sort_values("total", ascending=False))
        fig5 = go.Figure()
        fig5.add_trace(go.Bar(name="Total", x=area_cnt["area"],
                              y=area_cnt["total"], marker_color="#00d4ff", opacity=0.85))
        fig5.add_trace(go.Bar(name="Arrests", x=area_cnt["area"],
                              y=area_cnt["arrests"], marker_color="#10b981", opacity=0.85))
        fig5.update_layout(**cyber_layout(
            barmode="overlay", height=320,
            title=dict(text=f"Crime Volume by Sub-Area ({loc['short_name']})", font=dict(size=13,color="#8892b0")),
            xaxis=dict(tickangle=-25, **CYBER_AXIS), yaxis_title="Count",
            legend=dict(orientation="h", y=-0.3),
            margin=dict(t=40, r=20, b=80, l=55),
        ))
        st.plotly_chart(fig5, use_container_width=True)
        st.markdown(chart_box_close(), unsafe_allow_html=True)

# ─── TAB 3: Temporal ───────────────────────────────────────────────────────────
with tab3:
    r1, r2 = st.columns(2, gap="medium")
    with r1:
        st.markdown(chart_box_open("Crime by Day × Hour", "#7c3aed", "⏰"), unsafe_allow_html=True)
        section_divider("CRIME BY DAY OF WEEK × HOUR (HEATMAP)")
        dow_hour  = fdf.groupby(["day_of_week","hour"]).size().reset_index(name="count")
        dow_names = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
        pivot = dow_hour.pivot(index="day_of_week", columns="hour", values="count").fillna(0)
        pivot.index = [dow_names[i] for i in pivot.index]
        fig6 = go.Figure(go.Heatmap(
            z=pivot.values, x=list(pivot.columns), y=list(pivot.index),
            colorscale=[[0,"#0d1724"],[0.5,"#7c3aed"],[1,"#00d4ff"]],
            hovertemplate="<b>%{y} %{x}:00</b><br>%{z:,} crimes<extra></extra>",
        ))
        fig6.update_layout(**cyber_layout(
            height=320,
            title=dict(text="Crime Density: Day × Hour", font=dict(size=13,color="#8892b0")),
            xaxis_title="Hour of Day", yaxis_title="Day of Week",
        ))
        st.plotly_chart(fig6, use_container_width=True)
        st.markdown(chart_box_close(), unsafe_allow_html=True)

    with r2:
        st.markdown(chart_box_open("Crime by Month", "#f59e0b", "📆"), unsafe_allow_html=True)
        section_divider("CRIME BY MONTH")
        mon_cnt = fdf.groupby("month").size().reset_index(name="count")
        months  = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        mon_cnt["month_name"] = mon_cnt["month"].apply(lambda m: months[int(m)-1])
        fig7 = go.Figure(go.Bar(
            x=mon_cnt["month_name"], y=mon_cnt["count"],
            marker=dict(color=mon_cnt["count"],
                        colorscale=[[0,"#7c3aed"],[0.5,"#00d4ff"],[1,"#10b981"]],
                        showscale=False),
            hovertemplate="<b>%{x}</b><br>%{y:,} crimes<extra></extra>",
        ))
        fig7.update_layout(**cyber_layout(
            height=320,
            title=dict(text="Crimes by Month (Seasonality)", font=dict(size=13,color="#8892b0")),
            xaxis_title="Month", yaxis_title="Count",
        ))
        st.plotly_chart(fig7, use_container_width=True)
        st.markdown(chart_box_close(), unsafe_allow_html=True)

    st.markdown(chart_box_open("Arrest Rate by Crime Type", "#10b981", "✅"), unsafe_allow_html=True)
    section_divider("ARREST RATE BY CRIME TYPE")
    arr_by_type = (fdf.groupby("primary_type")
                   .agg(total=("id","count"), arrests=("arrest","sum"))
                   .reset_index())
    arr_by_type["arrest_rate"] = (arr_by_type["arrests"] / arr_by_type["total"] * 100).round(1)
    arr_by_type = arr_by_type.sort_values("arrest_rate", ascending=False).head(12)
    fig8 = px.bar(arr_by_type, x="primary_type", y="arrest_rate",
                  color="arrest_rate", color_continuous_scale=["#ef4444","#f59e0b","#10b981"],
                  labels={"primary_type":"Crime Type","arrest_rate":"Arrest Rate %"})
    fig8.update_coloraxes(showscale=False)
    fig8.update_layout(**cyber_layout(
        height=300,
        title=dict(text="Arrest Rate by Crime Type (%)", font=dict(size=13,color="#8892b0")),
        xaxis=dict(tickangle=-35, **CYBER_AXIS),
    ))
    st.plotly_chart(fig8, use_container_width=True)
    st.markdown(chart_box_close(), unsafe_allow_html=True)

# ─── TAB 4: Data Table ─────────────────────────────────────────────────────────
with tab4:
    section_divider("RAW CRIME DATA")
    show_cols = [c for c in ["date","primary_type","location_description",
                              "district","ward","arrest","latitude","longitude","year"]
                 if c in fdf.columns]
    sample_df = fdf[show_cols].sort_values("date", ascending=False).head(1000)
    st.markdown(f"Showing top **{len(sample_df):,}** rows (of {len(fdf):,} filtered)")
    st.dataframe(sample_df, use_container_width=True, height=420)
    csv = sample_df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download CSV", csv, "crime_filtered.csv", "text/csv")
