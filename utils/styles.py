"""CyberSight — Custom CSS & UI Components  (v2 — Full Animations)"""

import streamlit as st


def _clean_html(html: str) -> str:
    """Strip leading indentation and blank lines so Streamlit Markdown never treats HTML as a code block."""
    return "\n".join(line.lstrip() for line in html.splitlines() if line.strip())


def inject_css():
    css = _clean_html("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Exo+2:wght@300;400;600;700;900&family=Share+Tech+Mono&display=swap');

    /* ══════════════════════════════════════════════════════════
       ROOT VARIABLES
    ══════════════════════════════════════════════════════════ */
    :root {
        --primary:   #00d4ff;
        --secondary: #7c3aed;
        --success:   #10b981;
        --warning:   #f59e0b;
        --danger:    #ef4444;
        --bg-dark:   #0a0e1a;
        --bg-card:   #0d1724;
        --border:    rgba(0,212,255,0.15);
        --text:      #e8eaf6;
        --subtext:   #8892b0;
    }

    /* ══════════════════════════════════════════════════════════
       KEYFRAME ANIMATIONS
    ══════════════════════════════════════════════════════════ */

    /* Pulsing cyan glow */
    @keyframes pulse-glow {
        0%,100% { box-shadow: 0 0 8px rgba(0,212,255,0.25), 0 0 20px rgba(0,212,255,0.08); }
        50%      { box-shadow: 0 0 25px rgba(0,212,255,0.70), 0 0 55px rgba(0,212,255,0.30), 0 0 80px rgba(0,212,255,0.12); }
    }

    /* Pulsing purple glow */
    @keyframes pulse-purple {
        0%,100% { box-shadow: 0 0 8px rgba(124,58,237,0.25); }
        50%      { box-shadow: 0 0 30px rgba(124,58,237,0.75), 0 0 60px rgba(124,58,237,0.30); }
    }

    /* Pulsing red glow */
    @keyframes pulse-red {
        0%,100% { box-shadow: 0 0 8px rgba(239,68,68,0.25); }
        50%      { box-shadow: 0 0 30px rgba(239,68,68,0.75), 0 0 60px rgba(239,68,68,0.30); }
    }

    /* Pulsing green glow */
    @keyframes pulse-green {
        0%,100% { box-shadow: 0 0 8px rgba(16,185,129,0.25); }
        50%      { box-shadow: 0 0 30px rgba(16,185,129,0.75), 0 0 60px rgba(16,185,129,0.30); }
    }

    /* Border color cycle cyan → purple → cyan */
    @keyframes border-cycle {
        0%,100% { border-color: rgba(0,212,255,0.40); }
        33%      { border-color: rgba(124,58,237,0.60); }
        66%      { border-color: rgba(16,185,129,0.50); }
    }

    /* Scanning sweep line across a card */
    @keyframes scan-line {
        0%   { top: -4px; opacity: 0; }
        10%  { opacity: 1; }
        90%  { opacity: 1; }
        100% { top: 100%; opacity: 0; }
    }

    /* Blinking dot / badge */
    @keyframes blink-dot {
        0%,100% { opacity: 1; transform: scale(1); }
        50%      { opacity: 0.2; transform: scale(0.7); }
    }

    /* Gradient text shimmer */
    @keyframes shimmer {
        0%   { background-position: -200% center; }
        100% { background-position:  200% center; }
    }

    /* Float up-down */
    @keyframes float {
        0%,100% { transform: translateY(0); }
        50%      { transform: translateY(-6px); }
    }

    /* Spin (spinner overlay) */
    @keyframes spin { to { transform: rotate(360deg); } }

    /* Slide-in from left */
    @keyframes slide-in-left {
        from { opacity:0; transform: translateX(-30px); }
        to   { opacity:1; transform: translateX(0); }
    }

    /* Fade-in-up */
    @keyframes fade-up {
        from { opacity:0; transform: translateY(20px); }
        to   { opacity:1; transform: translateY(0); }
    }

    /* Radar pulse ring */
    @keyframes radar-ring {
        0%   { transform: scale(0.6); opacity: 0.9; }
        100% { transform: scale(2.2); opacity: 0; }
    }

    /* Banner border pulse */
    @keyframes banner-border {
        0%,100% { border-color: rgba(0,212,255,0.20); box-shadow: 0 0 60px rgba(0,212,255,0.06); }
        50%      { border-color: rgba(124,58,237,0.45); box-shadow: 0 0 80px rgba(124,58,237,0.10); }
    }

    /* Hero icon float + slight rotate */
    @keyframes hero-float {
        0%,100% { transform: translateY(0) rotate(0deg); }
        50%      { transform: translateY(-8px) rotate(3deg); }
    }

    /* Animated grid background */
    @keyframes grid-move {
        from { background-position: 0 0; }
        to   { background-position: 40px 40px; }
    }

    /* Icon circle pulse ring */
    @keyframes icon-ring {
        0%   { transform: scale(1);   opacity: 0.6; }
        100% { transform: scale(1.5); opacity: 0; }
    }

    /* ══════════════════════════════════════════════════════════
       GLOBAL BACKGROUND + FONT
    ══════════════════════════════════════════════════════════ */
    .stApp, .main { background: #0a0e1a !important; }
    .stApp {
        background-image:
            radial-gradient(ellipse at 10% 10%, rgba(0,212,255,0.05) 0%, transparent 55%),
            radial-gradient(ellipse at 90% 90%, rgba(124,58,237,0.05) 0%, transparent 55%),
            radial-gradient(ellipse at 50% 50%, rgba(16,185,129,0.02) 0%, transparent 70%) !important;
    }
    html, body, [class*="css"], .stMarkdown, .stMetric, button, input, select {
        font-family: 'Exo 2', sans-serif !important;
    }

    /* ══════════════════════════════════════════════════════════
       SIDEBAR
    ══════════════════════════════════════════════════════════ */
    [data-testid="stSidebar"] {
        background: #060a11 !important;
        border-right: 1px solid rgba(0,212,255,0.12) !important;
        transition: box-shadow 0.4s ease !important;
    }
    [data-testid="stSidebar"]:hover {
        box-shadow: 4px 0 30px rgba(0,212,255,0.08) !important;
    }
    [data-testid="stSidebar"] .stMarkdown h1,
    [data-testid="stSidebar"] .stMarkdown h2,
    [data-testid="stSidebar"] .stMarkdown h3 { color: #00d4ff !important; }

    /* Sidebar nav links hover glow */
    [data-testid="stSidebarNav"] a {
        border-radius: 8px !important;
        transition: all 0.25s ease !important;
        padding: 0.4rem 0.75rem !important;
    }
    [data-testid="stSidebarNav"] a:hover {
        background: rgba(0,212,255,0.08) !important;
        color: #00d4ff !important;
        box-shadow: inset 3px 0 0 #00d4ff !important;
        transform: translateX(4px) !important;
    }

    /* ══════════════════════════════════════════════════════════
       METRIC CONTAINERS — pulse + lift on hover
    ══════════════════════════════════════════════════════════ */
    [data-testid="metric-container"] {
        background: rgba(0,212,255,0.03) !important;
        border: 1px solid rgba(0,212,255,0.18) !important;
        border-radius: 14px !important;
        padding: 1.1rem 1.2rem !important;
        transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1) !important;
        animation: fade-up 0.5s ease both !important;
        position: relative !important;
        overflow: hidden !important;
    }
    [data-testid="metric-container"]::after {
        content: '';
        position: absolute;
        inset: 0;
        background: linear-gradient(135deg, rgba(0,212,255,0) 0%, rgba(0,212,255,0.04) 100%);
        opacity: 0;
        transition: opacity 0.35s ease;
        pointer-events: none;
        border-radius: 14px;
    }
    [data-testid="metric-container"]:hover {
        transform: translateY(-5px) scale(1.02) !important;
        border-color: rgba(0,212,255,0.55) !important;
        box-shadow: 0 0 25px rgba(0,212,255,0.25),
                    0 10px 40px rgba(0,0,0,0.5),
                    inset 0 0 15px rgba(0,212,255,0.04) !important;
        background: rgba(0,212,255,0.06) !important;
    }
    [data-testid="metric-container"]:hover::after { opacity: 1; }
    [data-testid="stMetricLabel"]  { color: #8892b0 !important; font-size: 0.82rem !important; text-transform: uppercase; letter-spacing: 0.06em; }
    [data-testid="stMetricValue"]  { color: #e8eaf6 !important; font-size: 2rem   !important; font-weight: 700 !important; }
    [data-testid="stMetricDelta"]  { font-size: 0.85rem !important; }

    /* ══════════════════════════════════════════════════════════
       BUTTONS — gradient shift + glow burst on hover
    ══════════════════════════════════════════════════════════ */
    .stButton > button {
        background: linear-gradient(135deg, rgba(0,212,255,0.08), rgba(124,58,237,0.08)) !important;
        border: 1px solid rgba(0,212,255,0.30) !important;
        color: #00d4ff !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        padding: 0.5rem 1.2rem !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        position: relative !important;
        overflow: hidden !important;
    }
    .stButton > button::before {
        content: '';
        position: absolute;
        top: 50%; left: 50%;
        width: 0; height: 0;
        background: rgba(0,212,255,0.20);
        border-radius: 50%;
        transform: translate(-50%, -50%);
        transition: width 0.5s ease, height 0.5s ease, opacity 0.5s ease;
        opacity: 0;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, rgba(0,212,255,0.22), rgba(124,58,237,0.22)) !important;
        border-color: #00d4ff !important;
        box-shadow: 0 0 25px rgba(0,212,255,0.40), 0 0 60px rgba(0,212,255,0.12) !important;
        transform: translateY(-2px) !important;
        color: #ffffff !important;
    }
    .stButton > button:hover::before {
        width: 300px; height: 300px; opacity: 0;
    }
    .stButton > button:active {
        transform: translateY(0) scale(0.97) !important;
        box-shadow: 0 0 10px rgba(0,212,255,0.25) !important;
    }

    /* ══════════════════════════════════════════════════════════
       INPUTS / SELECTBOX / SLIDER
    ══════════════════════════════════════════════════════════ */
    .stSelectbox > div > div,
    .stMultiSelect > div > div,
    .stTextInput > div > div > input {
        background: #0d1724 !important;
        border: 1px solid rgba(0,212,255,0.20) !important;
        border-radius: 8px !important;
        color: #e8eaf6 !important;
        transition: all 0.3s ease !important;
    }
    .stSelectbox > div > div:hover,
    .stMultiSelect > div > div:hover,
    .stTextInput > div > div > input:hover {
        border-color: rgba(0,212,255,0.55) !important;
        box-shadow: 0 0 12px rgba(0,212,255,0.15) !important;
    }
    .stSelectbox > div > div:focus-within,
    .stTextInput > div > div > input:focus {
        border-color: #00d4ff !important;
        box-shadow: 0 0 20px rgba(0,212,255,0.30) !important;
    }
    .stSlider [data-baseweb="thumb"]  { background: #00d4ff !important; border-color: #00d4ff !important; }
    .stSlider [data-baseweb="thumb"]:hover {
        box-shadow: 0 0 14px rgba(0,212,255,0.6) !important;
        transform: scale(1.25) !important;
    }

    /* ══════════════════════════════════════════════════════════
       TABS — sliding underline + colour shift
    ══════════════════════════════════════════════════════════ */
    .stTabs [data-baseweb="tab-list"] { border-bottom: 1px solid rgba(0,212,255,0.15) !important; gap: 0.5rem; }
    .stTabs [data-baseweb="tab"] {
        color: #8892b0 !important;
        border-radius: 6px 6px 0 0 !important;
        padding: 0.5rem 1.2rem !important;
        transition: all 0.25s ease !important;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #00d4ff !important;
        background: rgba(0,212,255,0.06) !important;
        transform: translateY(-1px) !important;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(0,212,255,0.08) !important;
        color: #00d4ff !important;
        border-bottom: 2px solid #00d4ff !important;
    }

    /* ══════════════════════════════════════════════════════════
       DATAFRAME — row highlight + header glow
    ══════════════════════════════════════════════════════════ */
    .stDataFrame {
        border: 1px solid rgba(0,212,255,0.12) !important;
        border-radius: 10px !important;
        overflow: hidden !important;
        transition: box-shadow 0.3s ease !important;
    }
    .stDataFrame:hover {
        box-shadow: 0 0 20px rgba(0,212,255,0.10) !important;
    }
    .stDataFrame thead th {
        background: #0d1724 !important;
        color: #00d4ff !important;
        border-bottom: 1px solid rgba(0,212,255,0.20) !important;
    }
    .stDataFrame tbody tr {
        transition: background 0.2s ease !important;
    }
    .stDataFrame tbody tr:hover td {
        background: rgba(0,212,255,0.06) !important;
    }

    /* ══════════════════════════════════════════════════════════
       PLOTLY CONTAINERS — lift + glow on hover
    ══════════════════════════════════════════════════════════ */
    .js-plotly-plot {
        border-radius: 14px !important;
        overflow: hidden !important;
        transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1) !important;
    }
    .js-plotly-plot:hover {
        box-shadow: 0 0 30px rgba(0,212,255,0.14),
                    0 12px 40px rgba(0,0,0,0.4) !important;
        transform: translateY(-3px) !important;
    }

    /* ══════════════════════════════════════════════════════════
       EXPANDER — hover border pulse
    ══════════════════════════════════════════════════════════ */
    .streamlit-expanderHeader {
        background: #0d1724 !important;
        border: 1px solid rgba(0,212,255,0.12) !important;
        border-radius: 8px !important;
        color: #e8eaf6 !important;
        transition: all 0.3s ease !important;
    }
    .streamlit-expanderHeader:hover {
        border-color: rgba(0,212,255,0.45) !important;
        box-shadow: 0 0 15px rgba(0,212,255,0.12) !important;
        color: #00d4ff !important;
    }

    /* ══════════════════════════════════════════════════════════
       MISC
    ══════════════════════════════════════════════════════════ */
    hr { border-color: rgba(0,212,255,0.08) !important; margin: 1.5rem 0 !important; }
    .stSuccess { background: rgba(16,185,129,0.10) !important; border: 1px solid rgba(16,185,129,0.30) !important; border-radius: 8px !important; }
    .stWarning { background: rgba(245,158,11,0.10) !important; border: 1px solid rgba(245,158,11,0.30) !important; border-radius: 8px !important; }
    .stError   { background: rgba(239,68,68,0.10)  !important; border: 1px solid rgba(239,68,68,0.30)  !important; border-radius: 8px !important; }
    .stSpinner > div { border-color: #00d4ff transparent transparent transparent !important; }
    ::-webkit-scrollbar       { width: 6px; height: 6px; }
    ::-webkit-scrollbar-track { background: #0a0e1a; }
    ::-webkit-scrollbar-thumb { background: rgba(0,212,255,0.3); border-radius: 3px; transition: background 0.3s; }
    ::-webkit-scrollbar-thumb:hover { background: #00d4ff; }

    /* ══════════════════════════════════════════════════════════
       PLOTLY CHART ELEMENT-CONTAINER HOVER (CSS-ONLY, NO BROKEN DIV)
    ══════════════════════════════════════════════════════════ */
    /* Wrap plotly blocks with a glowing card effect */
    [data-testid="stPlotlyChart"],
    div.element-container:has(.js-plotly-plot) {
        background: linear-gradient(135deg, rgba(13,23,36,0.55), rgba(10,14,26,0.70)) !important;
        border: 1px solid rgba(0,212,255,0.08) !important;
        border-radius: 16px !important;
        padding: 0.6rem !important;
        transition: all 0.35s cubic-bezier(0.4,0,0.2,1) !important;
        position: relative !important;
    }
    [data-testid="stPlotlyChart"]:hover,
    div.element-container:has(.js-plotly-plot):hover {
        border-color: rgba(0,212,255,0.38) !important;
        box-shadow: 0 0 32px rgba(0,212,255,0.14),
                    0 12px 40px rgba(0,0,0,0.45) !important;
        transform: translateY(-3px) !important;
    }
    /* Top accent line on chart cards */
    [data-testid="stPlotlyChart"]::before,
    div.element-container:has(.js-plotly-plot)::before {
        content: '';
        position: absolute;
        top: 0; left: 10%; right: 10%;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(0,212,255,0.4), transparent);
        border-radius: 50%;
        pointer-events: none;
    }

    /* ══════════════════════════════════════════════════════════
       CHART HEADER LABEL (chart_box_open output)
    ══════════════════════════════════════════════════════════ */
    .chart-section-label {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.14em;
        font-weight: 600;
        margin-bottom: 0.3rem;
        padding: 0.5rem 0.8rem;
        border-radius: 0 8px 8px 0;
        animation: fade-up 0.4s ease both;
    }

    /* ══════════════════════════════════════════════════════════
       LIVE BLINKING STATUS DOT (reusable class)
    ══════════════════════════════════════════════════════════ */
    .blink-dot {
        display: inline-block;
        width: 9px; height: 9px;
        border-radius: 50%;
        animation: blink-dot 1.2s ease-in-out infinite;
    }
    .blink-dot.cyan   { background: #00d4ff; box-shadow: 0 0 6px #00d4ff; }
    .blink-dot.green  { background: #10b981; box-shadow: 0 0 6px #10b981; }
    .blink-dot.red    { background: #ef4444; box-shadow: 0 0 6px #ef4444; }
    .blink-dot.purple { background: #7c3aed; box-shadow: 0 0 6px #7c3aed; }
    </style>
    """)
    st.markdown(css, unsafe_allow_html=True)


# ── Component: animated page header ──────────────────────────────────────────
def page_header(icon: str, title: str, subtitle: str):
    """Renders a styled, animated page header."""
    st.markdown(_clean_html(f"""
    <div style="
        padding: 1.5rem 0 1rem;
        border-bottom: 1px solid rgba(0,212,255,0.12);
        margin-bottom: 1.5rem;
        animation: slide-in-left 0.5s ease both;
    ">
        <div style="display:flex; align-items:center; gap:0.75rem;">
            <span style="font-size:2rem; animation: float 3s ease-in-out infinite;">{icon}</span>
            <div>
                <h1 style="
                    margin:0; padding:0;
                    font-size:1.9rem; font-weight:800;
                    background: linear-gradient(135deg, #00d4ff, #7c3aed, #00d4ff);
                    background-size: 200% auto;
                    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
                    background-clip: text;
                    animation: shimmer 3s linear infinite;
                ">{title}</h1>
                <p style="margin:0; color:#8892b0; font-size:0.9rem;">{subtitle}</p>
            </div>
        </div>
    </div>
    """), unsafe_allow_html=True)


# ── Component: animated KPI card ─────────────────────────────────────────────
def kpi_card(title: str, value: str, icon: str = "📊",
             color: str = "#00d4ff", delta: str = None, delta_good: bool = True):
    """Returns HTML for a glowing, animated glassmorphism KPI card."""
    delta_html = ""
    if delta:
        d_color = "#10b981" if delta_good else "#ef4444"
        delta_html = f'<div style="color:{d_color}; font-size:0.82rem; margin-top:0.4rem;">{delta}</div>'

    # Map color → glow CSS variable name
    glow_map = {
        "#00d4ff": "rgba(0,212,255,0.55)",
        "#ef4444": "rgba(239,68,68,0.55)",
        "#7c3aed": "rgba(124,58,237,0.55)",
        "#10b981": "rgba(16,185,129,0.55)",
        "#f59e0b": "rgba(245,158,11,0.55)",
    }
    glow = glow_map.get(color, "rgba(0,212,255,0.55)")
    glow_soft = glow.replace("0.55", "0.12")

    return _clean_html(f"""
    <div class="kpi-card" style="
        background: linear-gradient(135deg, rgba(13,23,36,0.9) 0%, rgba(10,14,26,0.95) 100%);
        border: 1px solid {color}30;
        border-left: 3px solid {color};
        border-radius: 16px;
        padding: 1.25rem 1.4rem;
        height: 100%;
        position: relative;
        overflow: hidden;
        cursor: pointer;
        transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1);
        animation: fade-up 0.6s ease both;
    "
    onmouseover="
        this.style.transform='translateY(-6px) scale(1.03)';
        this.style.borderColor='{color}';
        this.style.boxShadow='0 0 30px {glow}, 0 15px 40px rgba(0,0,0,0.5), inset 0 0 20px {glow_soft}';
        this.style.background='linear-gradient(135deg, rgba(13,23,36,0.95) 0%, {color}08 100%)';
        this.querySelector('.kpi-scan').style.animationPlayState='running';
    "
    onmouseout="
        this.style.transform='';
        this.style.borderColor='{color}30';
        this.style.boxShadow='';
        this.style.background='linear-gradient(135deg, rgba(13,23,36,0.9) 0%, rgba(10,14,26,0.95) 100%)';
        this.querySelector('.kpi-scan').style.animationPlayState='paused';
    ">
        <div class="kpi-scan" style="
            position: absolute; left: 0; right: 0; height: 2px; top: -4px;
            background: linear-gradient(90deg, transparent, {color}, transparent);
            animation: scan-line 1.5s linear infinite;
            animation-play-state: paused;
            pointer-events: none;
        "></div>
        <div style="
            position: absolute; top: 0; right: 0;
            width: 50px; height: 50px;
            background: radial-gradient(circle at top right, {color}15, transparent 70%);
            pointer-events: none;
        "></div>
        <div style="color:#8892b0; font-size:0.78rem; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:0.6rem; display:flex; align-items:center; gap:0.4rem;">
            <span style="font-size:1rem;">{icon}</span> {title}
        </div>
        <div style="color:#e8eaf6; font-size:1.95rem; font-weight:800; line-height:1.1; letter-spacing:-0.01em;">{value}</div>
        {delta_html}
    </div>
    """)


# ── Component: section divider ────────────────────────────────────────────────
def section_divider(label: str = ""):
    if label:
        st.markdown(_clean_html(f"""
        <div style="display:flex; align-items:center; gap:1rem; margin:1.5rem 0 1rem;">
            <div style="flex:1; height:1px; background:linear-gradient(90deg, transparent, rgba(0,212,255,0.25));"></div>
            <span style="
                color:#00d4ff; font-size:0.78rem; white-space:nowrap;
                text-transform:uppercase; letter-spacing:0.14em; font-weight:600;
                text-shadow: 0 0 10px rgba(0,212,255,0.4);
            ">{label}</span>
            <div style="flex:1; height:1px; background:linear-gradient(90deg, rgba(0,212,255,0.25), transparent);"></div>
        </div>"""), unsafe_allow_html=True)
    else:
        st.markdown('<hr>', unsafe_allow_html=True)


# ── Component: alert box ──────────────────────────────────────────────────────
def alert_box(message: str, kind: str = "info"):
    colors = {
        "info":    ("#00d4ff", "#00d4ff18"),
        "success": ("#10b981", "#10b98118"),
        "warning": ("#f59e0b", "#f59e0b18"),
        "danger":  ("#ef4444", "#ef444418"),
    }
    icons = {"info": "ℹ️", "success": "✅", "warning": "⚠️", "danger": "🚨"}
    border, bg = colors.get(kind, colors["info"])
    icon = icons.get(kind, "ℹ️")
    st.markdown(_clean_html(f"""
    <div style="background:{bg}; border:1px solid {border}40; border-left:3px solid {border};
                border-radius:10px; padding:0.9rem 1.2rem; margin:0.5rem 0; color:#e8eaf6;
                transition: all 0.3s ease; animation: fade-up 0.4s ease both;"
         onmouseover="this.style.boxShadow='0 0 20px {border}30'; this.style.borderLeftColor='{border}';"
         onmouseout="this.style.boxShadow=''; this.style.borderLeftColor='{border}';">
        {icon} &nbsp; {message}
    </div>"""), unsafe_allow_html=True)


# ── Component: module nav card ────────────────────────────────────────────────
def module_card(icon: str, name: str, desc: str, color: str = "#00d4ff"):
    """Animated module card with circular icon background."""
    return _clean_html(f"""
    <div style="
        background: linear-gradient(135deg, rgba(13,23,36,0.95), rgba(10,14,26,0.98));
        border: 1px solid {color}20;
        border-radius: 18px;
        padding: 1.5rem 1rem 1.2rem;
        text-align: center;
        height: 205px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        gap: 0.4rem;
        position: relative;
        overflow: hidden;
        cursor: pointer;
        transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1);
        animation: fade-up 0.6s ease both;
    "
    onmouseover="
        this.style.transform='translateY(-8px) scale(1.04)';
        this.style.borderColor='{color}80';
        this.style.boxShadow='0 0 40px {color}30, 0 18px 50px rgba(0,0,0,0.6)';
        this.style.background='linear-gradient(135deg, {color}10, rgba(10,14,26,0.98))';
        this.querySelector('.mod-icon-wrap').style.boxShadow='0 0 24px {color}70, 0 0 48px {color}30';
        this.querySelector('.mod-icon-wrap').style.borderColor='{color}';
        this.querySelector('.mod-icon-wrap').style.background='radial-gradient(circle, {color}30 0%, {color}10 60%, transparent 100%)';
        this.querySelector('.mod-icon-emoji').style.transform='scale(1.3) rotate(-8deg)';
    "
    onmouseout="
        this.style.transform='';
        this.style.borderColor='{color}20';
        this.style.boxShadow='';
        this.style.background='linear-gradient(135deg, rgba(13,23,36,0.95), rgba(10,14,26,0.98))';
        this.querySelector('.mod-icon-wrap').style.boxShadow='0 0 10px {color}25';
        this.querySelector('.mod-icon-wrap').style.borderColor='{color}40';
        this.querySelector('.mod-icon-wrap').style.background='radial-gradient(circle, {color}18 0%, {color}06 60%, transparent 100%)';
        this.querySelector('.mod-icon-emoji').style.transform='';
    ">
        <div class="mod-icon-wrap" style="
            width: 68px; height: 68px;
            border-radius: 50%;
            background: radial-gradient(circle, {color}18 0%, {color}06 60%, transparent 100%);
            border: 1.5px solid {color}40;
            display: flex; align-items: center; justify-content: center;
            box-shadow: 0 0 10px {color}25;
            transition: all 0.35s ease;
            flex-shrink: 0;
        ">
            <span class="mod-icon-emoji" style="font-size:2rem; display:block; transition: transform 0.35s ease; line-height:1;">{icon}</span>
        </div>
        <div style="color:{color}; font-weight:700; font-size:0.95rem; letter-spacing:0.03em; margin-top:0.2rem;">{name}</div>
        <div style="color:#8892b0; font-size:0.76rem; line-height:1.45; padding:0 0.3rem;">{desc}</div>
    </div>
    """)


# ── Component: glowing stat badge ─────────────────────────────────────────────
def stat_badge(label: str, value: str, color: str = "#00d4ff"):
    dot_cls = "cyan" if color == "#00d4ff" else "green" if color == "#10b981" else "red" if color == "#ef4444" else "purple"
    return _clean_html(f"""<span style="
        display:inline-flex; align-items:center; gap:0.4rem;
        background:{color}12; border:1px solid {color}35;
        border-radius:20px; padding:0.25rem 0.75rem;
        color:{color}; font-size:0.82rem; font-weight:600;
        transition:all 0.3s ease; cursor:default;
    "
    onmouseover="this.style.background='{color}25';this.style.boxShadow='0 0 14px {color}50';this.style.transform='scale(1.05)';"
    onmouseout="this.style.background='{color}12';this.style.boxShadow='';this.style.transform='';">
        <span class="blink-dot {dot_cls}"></span>
        {label}: <strong>{value}</strong>
    </span>""")


# ── Component: hoverable chart container ──────────────────────────────────────
def chart_box_open(title: str = "", accent: str = "#00d4ff", icon: str = ""):
    """
    Renders a self-contained glowing card-header label above a chart section.
    Fully closed HTML — no dangling divs. No chart_box_close() needed.
    chart_box_close() is kept as a no-op for backward compatibility.
    """
    if not title:
        return ""
    dot_cls = ("cyan"   if accent == "#00d4ff" else
               "green"  if accent == "#10b981" else
               "red"    if accent == "#ef4444" else "purple")
    icon_part = f"{icon} " if icon else ""
    return _clean_html(f"""
    <div style="
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.14em;
        color: {accent};
        font-weight: 700;
        padding: 0.45rem 1rem 0.45rem 0.75rem;
        background: linear-gradient(90deg, {accent}12, {accent}04, transparent);
        border-left: 2px solid {accent};
        border-radius: 0 8px 8px 0;
        margin-bottom: 0.3rem;
        text-shadow: 0 0 8px {accent}80;
        animation: fade-up 0.4s ease both;
        cursor: default;
        transition: all 0.3s ease;
    "
    onmouseover="this.style.paddingLeft='1.1rem'; this.style.boxShadow='0 0 16px {accent}30';"
    onmouseout="this.style.paddingLeft='0.75rem'; this.style.boxShadow='';">
        <span class="blink-dot {dot_cls}"></span>
        {icon_part}{title}
    </div>
    """)


def chart_box_close():
    """No-op — kept for backward compatibility. chart_box_open() is now self-contained."""
    return ""


# ── Component: info tooltip badge ─────────────────────────────────────────────
def info_row(*badges_html: str):
    """Renders a horizontal row of stat_badge items."""
    import streamlit as st
    inner = " &nbsp; ".join(badges_html)
    st.markdown(
        f'<div style="display:flex;flex-wrap:wrap;gap:0.5rem;margin:0.4rem 0 0.8rem;">{inner}</div>',
        unsafe_allow_html=True
    )
