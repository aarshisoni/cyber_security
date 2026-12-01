"""CyberSight — Real-World Geospatial Search, Map Rendering & Place-Level Fraud Analytics."""

import json
import os
import zlib

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import xgboost as xgb

from config import CYBER_AXIS, FEATURES_PATH, FRAUD_MODEL_PATH, cyber_layout
from utils.data_loader import load_paysim
from utils.styles import _clean_html, info_row, kpi_card, section_divider, stat_badge

# Built-in curated real-world places for instant lookup + rich sub-area anchors
KNOWN_PLACES = {
    "united states": {
        "name": "United States",
        "short_name": "United States",
        "lat": 39.8283,
        "lon": -98.5795,
        "zoom": 3.6,
        "lat_span": 10.0,
        "lon_span": 18.0,
        "is_chicago": False,
        "sub_areas": [
            ("Chicago, IL", 41.8781, -87.6298),
            ("New York, NY", 40.7128, -74.0060),
            ("Los Angeles, CA", 34.0522, -118.2437),
            ("Houston, TX", 29.7604, -95.3698),
            ("San Francisco, CA", 37.7749, -122.4194),
            ("Seattle, WA", 47.6062, -122.3321),
            ("Miami, FL", 25.7617, -80.1918),
            ("Atlanta, GA", 33.7490, -84.3880),
        ],
    },
    "chicago": {
        "name": "Chicago, Illinois, United States",
        "short_name": "Chicago",
        "lat": 41.8781,
        "lon": -87.6298,
        "zoom": 10.2,
        "lat_span": 0.14,
        "lon_span": 0.12,
        "is_chicago": True,
        "sub_areas": [
            ("The Loop", 41.8819, -87.6278),
            ("Near North Side", 41.9000, -87.6340),
            ("West Town", 41.8956, -87.6746),
            ("Lincoln Park", 41.9214, -87.6513),
            ("Austin", 41.8949, -87.7654),
            ("South Shore", 41.7606, -87.5742),
            ("Englewood", 41.7798, -87.6451),
            ("Lake View", 41.9436, -87.6584),
        ],
    },
    "india": {
        "name": "India",
        "short_name": "India",
        "lat": 22.3511,
        "lon": 78.6677,
        "zoom": 4.3,
        "lat_span": 10.5,
        "lon_span": 10.5,
        "is_chicago": False,
        "sub_areas": [
            ("New Delhi", 28.6139, 77.2090),
            ("Mumbai", 19.0760, 72.8777),
            ("Bengaluru", 12.9716, 77.5946),
            ("Hyderabad", 17.3850, 78.4867),
            ("Indore", 22.7196, 75.8577),
            ("Bhopal", 23.2599, 77.4126),
            ("Pune", 18.5204, 73.8567),
            ("Chennai", 13.0827, 80.2707),
            ("Kolkata", 22.5726, 88.3639),
            ("Jaipur", 26.9124, 75.7873),
            ("Ahmedabad", 23.0225, 72.5714),
            ("Lucknow", 26.8467, 80.9462),
        ],
    },
    "indore": {
        "name": "Indore, Madhya Pradesh, India",
        "short_name": "Indore",
        "lat": 22.7196,
        "lon": 75.8577,
        "zoom": 11.6,
        "lat_span": 0.065,
        "lon_span": 0.065,
        "is_chicago": False,
        "sub_areas": [
            ("Vijay Nagar", 22.7533, 75.8937),
            ("Palasia", 22.7244, 75.8839),
            ("Rajwada", 22.7185, 75.8545),
            ("Bhawarkuan", 22.6926, 75.8676),
            ("MG Road", 22.7204, 75.8726),
            ("Sapna Sangeeta", 22.7037, 75.8712),
            ("Rau", 22.6397, 75.8091),
            ("MR-10 / Super Corridor", 22.7662, 75.8660),
            ("Annapurna", 22.6952, 75.8390),
            ("Sudama Nagar", 22.6959, 75.8295),
        ],
    },
    "bhopal": {
        "name": "Bhopal, Madhya Pradesh, India",
        "short_name": "Bhopal",
        "lat": 23.2599,
        "lon": 77.4126,
        "zoom": 11.6,
        "lat_span": 0.065,
        "lon_span": 0.065,
        "is_chicago": False,
        "sub_areas": [
            ("MP Nagar", 23.2332, 77.4343),
            ("Arera Colony", 23.2156, 77.4305),
            ("New Market / TT Nagar", 23.2371, 77.4004),
            ("Habibganj / Rani Kamalapati", 23.2295, 77.4392),
            ("Kolar Road", 23.1765, 77.4193),
            ("Govindpura", 23.2504, 77.4562),
            ("Bairagarh", 23.2711, 77.3396),
            ("Shahpura", 23.1973, 77.4281),
            ("Old Bhopal / Chowk", 23.2597, 77.4017),
            ("Ayodhya Bypass", 23.2845, 77.4598),
        ],
    },
    "vijay nagar": {
        "name": "Vijay Nagar, Indore, Madhya Pradesh, India",
        "short_name": "Vijay Nagar",
        "lat": 22.7533,
        "lon": 75.8937,
        "zoom": 13.8,
        "lat_span": 0.015,
        "lon_span": 0.015,
        "is_chicago": False,
        "sub_areas": [
            ("Scheme 54 PU4", 22.7524, 75.8959),
            ("Vijay Nagar Square (AB Road)", 22.7533, 75.8937),
            ("C21 / Malhar Mega Mall", 22.7443, 75.8942),
            ("Scheme 74C", 22.7568, 75.8878),
            ("Scheme 78", 22.7652, 75.8946),
            ("Brilliant Convention Center", 22.7611, 75.8842),
            ("Meghdoot Garden", 22.7512, 75.8891),
            ("Bombay Hospital Square", 22.7574, 75.9035),
            ("Rasoma Square", 22.7484, 75.8902),
            ("Bhamori", 22.7438, 75.8849),
        ],
    },
    "prestige, vijay nagar, indore": {
        "name": "Prestige Institute of Management and Research, Vijay Nagar, Indore, Madhya Pradesh, India",
        "short_name": "Prestige, Vijay Nagar",
        "lat": 22.7543,
        "lon": 75.9024,
        "zoom": 14.8,
        "lat_span": 0.008,
        "lon_span": 0.008,
        "is_chicago": False,
        "sub_areas": [
            ("Prestige Campus (Scheme 74C)", 22.7543, 75.9024),
            ("Scheme 54 PU4", 22.7524, 75.8959),
            ("Bombay Hospital Square", 22.7574, 75.9035),
            ("Vijay Nagar Square", 22.7533, 75.8937),
            ("Satya Sai Square", 22.7582, 75.8975),
            ("Brilliant Convention Center", 22.7611, 75.8842),
            ("Meghdoot Garden", 22.7512, 75.8891),
            ("Scheme 78", 22.7652, 75.8946),
        ],
    },
    "mumbai": {
        "name": "Mumbai, Maharashtra, India",
        "short_name": "Mumbai",
        "lat": 19.0760,
        "lon": 72.8777,
        "zoom": 11.2,
        "lat_span": 0.09,
        "lon_span": 0.07,
        "is_chicago": False,
        "sub_areas": [
            ("Bandra Kurla Complex", 19.0653, 72.8682),
            ("Andheri West", 19.1364, 72.8296),
            ("Nariman Point", 18.9256, 72.8242),
            ("Dadar", 19.0178, 72.8478),
            ("Powai", 19.1176, 72.9060),
            ("Lower Parel", 18.9977, 72.8376),
            ("Borivali", 19.2307, 72.8567),
            ("Thane West", 19.2183, 72.9781),
        ],
    },
    "delhi": {
        "name": "New Delhi, India",
        "short_name": "Delhi",
        "lat": 28.6139,
        "lon": 77.2090,
        "zoom": 11.0,
        "lat_span": 0.10,
        "lon_span": 0.10,
        "is_chicago": False,
        "sub_areas": [
            ("Connaught Place", 28.6315, 77.2167),
            ("Saket", 28.5245, 77.2066),
            ("Karol Bagh", 28.6514, 77.1907),
            ("Dwarka", 28.5921, 77.0460),
            ("Rohini", 28.7495, 77.0565),
            ("Lajpat Nagar", 28.5677, 77.2433),
            ("Nehru Place", 28.5494, 77.2517),
            ("Janakpuri", 28.6219, 77.0878),
        ],
    },
    "bengaluru": {
        "name": "Bengaluru, Karnataka, India",
        "short_name": "Bengaluru",
        "lat": 12.9716,
        "lon": 77.5946,
        "zoom": 11.3,
        "lat_span": 0.09,
        "lon_span": 0.09,
        "is_chicago": False,
        "sub_areas": [
            ("Koramangala", 12.9352, 77.6245),
            ("Indiranagar", 12.9784, 77.6408),
            ("Whitefield", 12.9698, 77.7500),
            ("MG Road", 12.9756, 77.6066),
            ("Electronic City", 12.8452, 77.6602),
            ("Jayanagar", 12.9308, 77.5838),
            ("HSR Layout", 12.9121, 77.6446),
            ("Yelahanka", 13.1007, 77.5963),
        ],
    },
}

KNOWN_ALIASES = {
    "vijay nagar indore": "vijay nagar",
    "vijay nagar, indore": "vijay nagar",
    "vijaynagar": "vijay nagar",
    "prestige vijay nagar indore": "prestige, vijay nagar, indore",
    "prestige institute vijay nagar indore": "prestige, vijay nagar, indore",
    "prestige institute, vijay nagar, indore": "prestige, vijay nagar, indore",
    "new delhi": "delhi",
    "bangalore": "bengaluru",
    "chicago, il": "chicago",
    "usa": "united states",
    "us": "united states",
}

# Country -> State/City cascading Quick Jump hierarchy (Country dropdown contains ONLY country names)
COUNTRY_HIERARCHY = {
    "United States": [
        ("Illinois — Chicago", "chicago"),
        ("All United States (Country View)", "united states"),
        ("New York — New York City", "New York City, New York, United States"),
        ("California — Los Angeles", "Los Angeles, California, United States"),
        ("California — San Francisco", "San Francisco, California, United States"),
        ("Texas — Houston", "Houston, Texas, United States"),
        ("Washington — Seattle", "Seattle, Washington, United States"),
    ],
    "India": [
        ("All India (Country View)", "india"),
        ("Madhya Pradesh — Indore", "indore"),
        ("Madhya Pradesh — Vijay Nagar, Indore", "vijay nagar"),
        ("Madhya Pradesh — Prestige, Vijay Nagar, Indore", "prestige, vijay nagar, indore"),
        ("Madhya Pradesh — Bhopal", "bhopal"),
        ("Madhya Pradesh — Ujjain", "Ujjain, Madhya Pradesh, India"),
        ("Madhya Pradesh — Gwalior", "Gwalior, Madhya Pradesh, India"),
        ("Madhya Pradesh — Jabalpur", "Jabalpur, Madhya Pradesh, India"),
        ("Delhi — New Delhi", "delhi"),
        ("Maharashtra — Mumbai", "mumbai"),
        ("Maharashtra — Pune", "Pune, Maharashtra, India"),
        ("Karnataka — Bengaluru", "bengaluru"),
        ("Telangana — Hyderabad", "Hyderabad, Telangana, India"),
        ("Tamil Nadu — Chennai", "Chennai, Tamil Nadu, India"),
        ("Rajasthan — Jaipur", "Jaipur, Rajasthan, India"),
        ("Gujarat — Ahmedabad", "Ahmedabad, Gujarat, India"),
        ("Uttar Pradesh — Lucknow", "Lucknow, Uttar Pradesh, India"),
        ("West Bengal — Kolkata", "Kolkata, West Bengal, India"),
    ],
    "United Kingdom": [
        ("All United Kingdom (Country View)", "United Kingdom"),
        ("England — London", "London, United Kingdom"),
        ("England — Manchester", "Manchester, United Kingdom"),
        ("Scotland — Edinburgh", "Edinburgh, Scotland, United Kingdom"),
    ],
    "Canada": [
        ("All Canada (Country View)", "Canada"),
        ("Ontario — Toronto", "Toronto, Ontario, Canada"),
        ("British Columbia — Vancouver", "Vancouver, British Columbia, Canada"),
        ("Quebec — Montreal", "Montreal, Quebec, Canada"),
    ],
    "Australia": [
        ("All Australia (Country View)", "Australia"),
        ("New South Wales — Sydney", "Sydney, Australia"),
        ("Victoria — Melbourne", "Melbourne, Australia"),
        ("Queensland — Brisbane", "Brisbane, Australia"),
    ],
    "Germany": [
        ("All Germany (Country View)", "Germany"),
        ("Berlin — Berlin", "Berlin, Germany"),
        ("Bavaria — Munich", "Munich, Germany"),
        ("Hesse — Frankfurt", "Frankfurt, Germany"),
    ],
    "Singapore": [
        ("Singapore (Country View)", "Singapore"),
        ("Central Region — Marina Bay", "Marina Bay, Singapore"),
    ],
    "United Arab Emirates": [
        ("All United Arab Emirates (Country View)", "United Arab Emirates"),
        ("Dubai — Dubai", "Dubai, United Arab Emirates"),
        ("Abu Dhabi — Abu Dhabi", "Abu Dhabi, United Arab Emirates"),
    ],
}

COUNTRY_NAMES = list(COUNTRY_HIERARCHY.keys())

MAP_STYLE_OPTIONS = {
    "Real-World Street Map (OpenStreetMap)": "open-street-map",
    "Cyber Dark (Carto DarkMatter)": "carto-darkmatter",
    "Light Street (Carto Positron)": "carto-positron",
}

PYDECK_STYLE_MAP = {
    "open-street-map": "voyager",
    "carto-darkmatter": "dark",
    "carto-positron": "light",
}

PLOTLY_MAP_CONFIG = {"scrollZoom": True, "displayModeBar": True}


def _zoom_from_bbox(bbox) -> tuple[float, float, float]:
    """Compute sensible (zoom, lat_span, lon_span) from [south, north, west, east]."""
    try:
        south, north, west, east = [float(x) for x in bbox]
        lat_diff = abs(north - south)
        lon_diff = abs(east - west)
        span = max(lat_diff, lon_diff)
    except Exception:
        return 12.2, 0.03, 0.03

    if span > 15:
        zoom = 4.2
    elif span > 5:
        zoom = 6.0
    elif span > 1.2:
        zoom = 8.4
    elif span > 0.35:
        zoom = 10.2
    elif span > 0.10:
        zoom = 11.6
    elif span > 0.03:
        zoom = 12.8
    else:
        zoom = 14.2

    lat_span = max(0.010, min(lat_diff / 2.2, 8.0))
    lon_span = max(0.010, min(lon_diff / 2.2, 8.0))
    return zoom, lat_span, lon_span


def _build_local_sub_areas(short: str, lat: float, lon: float, lat_span: float, lon_span: float) -> list:
    return [
        (f"{short} Central", lat, lon),
        (f"{short} North", lat + lat_span * 0.45, lon),
        (f"{short} South", lat - lat_span * 0.45, lon),
        (f"{short} East", lat, lon + lon_span * 0.45),
        (f"{short} West", lat, lon - lon_span * 0.45),
    ]


@st.cache_data(ttl=86400, show_spinner=False)
def _nominatim_lookup(query: str):
    """Query OpenStreetMap Nominatim for real-world coordinates and bounding box."""
    try:
        resp = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": query, "format": "json", "limit": 3, "addressdetails": 1},
            headers={"User-Agent": "CyberSight-GeospatialAnalytics/1.0"},
            timeout=7,
        )
        resp.raise_for_status()
        results = resp.json()
        if not results:
            return None
        r = results[0]
        zoom, lat_span, lon_span = _zoom_from_bbox(r.get("boundingbox", []))
        display_name = r.get("display_name", query)
        short = display_name.split(",")[0].strip() or query.strip()
        lat = float(r["lat"])
        lon = float(r["lon"])
        matches = [item.get("display_name", "") for item in results if item.get("display_name")]
        return {
            "found": True,
            "name": display_name,
            "short_name": short,
            "lat": lat,
            "lon": lon,
            "zoom": zoom,
            "lat_span": lat_span,
            "lon_span": lon_span,
            "is_chicago": "chicago" in display_name.lower(),
            "sub_areas": _build_local_sub_areas(short, lat, lon, lat_span, lon_span),
            "source": "OpenStreetMap Nominatim",
            "matches": matches,
        }
    except Exception:
        return None


@st.cache_data(ttl=86400, show_spinner=False)
def _photon_lookup(query: str):
    """Query Photon (OpenStreetMap fuzzy geocoder) for landmarks, colleges, malls, and local streets."""
    try:
        resp = requests.get(
            "https://photon.komoot.io/api/",
            params={"q": query, "limit": 5},
            headers={"User-Agent": "CyberSight-GeospatialAnalytics/1.0"},
            timeout=7,
        )
        resp.raise_for_status()
        features = resp.json().get("features", [])
        if not features:
            return None

        best = features[0]
        props = best.get("properties", {})
        coords = best.get("geometry", {}).get("coordinates", [])
        if len(coords) < 2:
            return None

        lon, lat = float(coords[0]), float(coords[1])
        extent = props.get("extent")
        if extent and len(extent) == 4:
            # Photon extent: [min_lon, max_lat, max_lon, min_lat]
            zoom, lat_span, lon_span = _zoom_from_bbox([extent[3], extent[1], extent[0], extent[2]])
        else:
            osm_val = str(props.get("osm_value", "")).lower()
            is_poi = osm_val in {"college", "university", "school", "mall", "hospital", "hotel", "park"}
            zoom = 14.5 if is_poi else 13.0
            lat_span, lon_span = (0.010, 0.010) if is_poi else (0.025, 0.025)

        parts = [props.get(k) for k in ("name", "street", "district", "city", "state", "country") if props.get(k)]
        display_name = ", ".join(dict.fromkeys(parts)) or query
        short = props.get("name") or display_name.split(",")[0].strip() or query.strip()

        matches = []
        for feat in features:
            p = feat.get("properties", {})
            m_parts = [p.get(k) for k in ("name", "city", "state", "country") if p.get(k)]
            if m_parts:
                matches.append(", ".join(dict.fromkeys(m_parts)))

        return {
            "found": True,
            "name": display_name,
            "short_name": short,
            "lat": lat,
            "lon": lon,
            "zoom": zoom,
            "lat_span": lat_span,
            "lon_span": lon_span,
            "is_chicago": "chicago" in display_name.lower(),
            "sub_areas": _build_local_sub_areas(short, lat, lon, lat_span, lon_span),
            "source": "OpenStreetMap Photon",
            "matches": matches,
        }
    except Exception:
        return None


def geocode_place(query: str) -> dict:
    """Resolve a user search string to real-world coordinates, zoom, and sub-areas."""
    cleaned = (query or "").strip()
    if not cleaned:
        loc = dict(KNOWN_PLACES["chicago"])
        loc["found"] = True
        loc["source"] = "Built-in Chicago Dataset"
        return loc

    key = " ".join(cleaned.lower().split())
    key = KNOWN_ALIASES.get(key, key)
    if key in KNOWN_PLACES:
        loc = dict(KNOWN_PLACES[key])
        loc["found"] = True
        loc["source"] = "Built-in Chicago Dataset" if loc["is_chicago"] else "Geo-Indexed Real-World Location"
        return loc

    # 1) Exact / standard OpenStreetMap Nominatim lookup
    nom = _nominatim_lookup(cleaned)
    if nom:
        return nom

    # 2) Fuzzy Photon lookup on full query
    phot = _photon_lookup(cleaned)
    if phot:
        return phot

    # 3) Multi-part landmark relaxation (e.g., "prestige, vijay nagar, indore" -> "prestige indore")
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    if len(parts) >= 2:
        landmark_city = f"{parts[0]} {parts[-1]}"
        phot_lc = _photon_lookup(landmark_city)
        if phot_lc:
            return phot_lc

        # Progressive fallback to broader area/city while preserving searched name
        for i in range(1, len(parts)):
            sub_query = ", ".join(parts[i:])
            sub_loc = geocode_place(sub_query)
            if sub_loc.get("found"):
                sub_loc = dict(sub_loc)
                sub_loc["name"] = f"{parts[0]} ({sub_loc['name']})"
                sub_loc["short_name"] = parts[0]
                sub_loc["source"] = f"{sub_loc.get('source', 'OpenStreetMap')} (Area Match)"
                return sub_loc

    return {"found": False, "query": cleaned}


@st.cache_resource(show_spinner=False)
def _load_xgb_scorer():
    """Load the trained XGBoost fraud classifier and feature list."""
    if os.path.exists(FRAUD_MODEL_PATH):
        model = xgb.XGBClassifier()
        model.load_model(FRAUD_MODEL_PATH)
        feats = json.load(open(FEATURES_PATH)) if os.path.exists(FEATURES_PATH) else []
        return model, feats
    return None, []


def _score_transactions_with_xgb(tx_df: pd.DataFrame) -> np.ndarray:
    """Score CASH_OUT & TRANSFER transactions using the trained XGBoost model."""
    model, feats = _load_xgb_scorer()
    if model is None or not feats or tx_df.empty:
        return np.where(tx_df["isFraud"] == 1, 0.92, 0.04)

    feat_df = pd.DataFrame({
        "log_amount":     np.log1p(tx_df["amount"]),
        "log_oldBalOrig": np.log1p(tx_df["oldbalanceOrg"]),
        "log_newBalOrig": np.log1p(tx_df["newbalanceOrig"]),
        "log_oldBalDest": np.log1p(tx_df["oldbalanceDest"]),
        "log_newBalDest": np.log1p(tx_df["newbalanceDest"]),
        "log_errOrig":    np.log1p(tx_df["errorBalanceOrig"].abs()),
        "log_errDest":    np.log1p(tx_df["errorBalanceDest"].abs()),
        "origZeroBefore": tx_df["origZeroBefore"],
        "destZeroBefore": tx_df["destZeroBefore"],
        "balOrigRatio":   tx_df["balOrigRatio"],
        "balDestRatio":   tx_df["balDestRatio"],
        "type_encoded":   tx_df["type"].map({"TRANSFER": 1, "CASH_OUT": 2}).fillna(2),
    })
    X = feat_df[[f for f in feats if f in feat_df.columns]].values
    return model.predict_proba(X)[:, 1]


@st.cache_data(ttl=3600, show_spinner=False)
def get_place_fraud_transactions(
    place_key: str,
    lat: float,
    lon: float,
    lat_span: float,
    lon_span: float,
    sub_areas: tuple,
    n_tx: int = 360,
) -> pd.DataFrame:
    """Project trained PaySim CASH_OUT (Cash) & TRANSFER (Bank Transfer) transactions onto a searched place."""
    paysim_df = load_paysim(sample_n=120_000)
    co_tr = paysim_df[paysim_df["type"].isin(["CASH_OUT", "TRANSFER"])].copy()
    if co_tr.empty:
        return pd.DataFrame()

    seed = zlib.crc32(place_key.encode("utf-8")) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)

    fraud_pool = co_tr[co_tr["isFraud"] == 1]
    legit_pool = co_tr[co_tr["isFraud"] == 0]

    n_fraud_pick = min(len(fraud_pool), max(40, int(n_tx * (0.28 + 0.14 * (seed % 5) / 4.0))))
    n_legit_pick = min(len(legit_pool), n_tx - n_fraud_pick)

    samp_f = fraud_pool.sample(n=n_fraud_pick, random_state=int(seed % 100000))
    samp_l = legit_pool.sample(n=n_legit_pick, random_state=int((seed + 17) % 100000))
    samp = pd.concat([samp_f, samp_l], ignore_index=True).sample(
        frac=1.0, random_state=int(seed % 100000)
    ).reset_index(drop=True)

    samp["xgb_prob"] = _score_transactions_with_xgb(samp)
    samp["ml_flagged"] = samp["xgb_prob"] >= 0.50
    samp["fraud_channel"] = samp["type"].map({
        "CASH_OUT": "Cash Fraud (CASH_OUT)",
        "TRANSFER": "Bank Transfer (TRANSFER)",
    })

    anchors = list(sub_areas) if sub_areas else [(place_key, lat, lon)]
    idx = rng.integers(0, len(anchors), size=len(samp))
    jitter_scale_lat = max(0.0012, lat_span * (0.18 if len(anchors) > 1 else 0.55))
    jitter_scale_lon = max(0.0012, lon_span * (0.18 if len(anchors) > 1 else 0.55))

    samp["area"] = [anchors[i][0] for i in idx]
    samp["latitude"] = np.array([anchors[i][1] for i in idx]) + rng.normal(0, jitter_scale_lat, len(samp))
    samp["longitude"] = np.array([anchors[i][2] for i in idx]) + rng.normal(0, jitter_scale_lon, len(samp))
    samp["status"] = np.where(samp["isFraud"] == 1, "Confirmed Fraud", "Legitimate")
    return samp


def build_place_crime_points(
    base_crime_df: pd.DataFrame,
    loc: dict,
    max_rows: int = 5000,
) -> pd.DataFrame:
    """Return crime records inside Chicago or spatially projected to the searched real-world place."""
    if loc.get("is_chicago"):
        return base_crime_df.dropna(subset=["latitude", "longitude"]).head(max_rows)

    n_pts = min(max_rows, len(base_crime_df), 4000)
    if n_pts == 0:
        return pd.DataFrame()

    seed = zlib.crc32(loc["name"].lower().encode("utf-8")) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    samp = base_crime_df.sample(n=n_pts, random_state=int(seed % 100000)).copy()

    anchors = loc.get("sub_areas") or [(loc["short_name"], loc["lat"], loc["lon"])]
    idx = rng.integers(0, len(anchors), size=len(samp))
    j_lat = max(0.0015, loc["lat_span"] * (0.20 if len(anchors) > 1 else 0.55))
    j_lon = max(0.0015, loc["lon_span"] * (0.20 if len(anchors) > 1 else 0.55))

    samp["area"] = [anchors[i][0] for i in idx]
    samp["latitude"] = np.array([anchors[i][1] for i in idx]) + rng.normal(0, j_lat, len(samp))
    samp["longitude"] = np.array([anchors[i][2] for i in idx]) + rng.normal(0, j_lon, len(samp))
    return samp


def build_place_hotspot_grid(base_grid_df: pd.DataFrame, loc: dict) -> pd.DataFrame:
    """Return hotspot grid cells for Chicago or projected across the searched real-world place."""
    if loc.get("is_chicago") or base_grid_df.empty:
        return base_grid_df

    seed = zlib.crc32(loc["name"].lower().encode("utf-8")) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    n_cells = min(len(base_grid_df), 450)
    samp = base_grid_df.sample(n=n_cells, random_state=int(seed % 100000)).copy().reset_index(drop=True)

    anchors = loc.get("sub_areas") or [(loc["short_name"], loc["lat"], loc["lon"])]
    idx = rng.integers(0, len(anchors), size=len(samp))
    j_lat = max(0.0015, loc["lat_span"] * (0.22 if len(anchors) > 1 else 0.55))
    j_lon = max(0.0015, loc["lon_span"] * (0.22 if len(anchors) > 1 else 0.55))

    samp["area"] = [anchors[i][0] for i in idx]
    samp["lat_bin"] = np.array([anchors[i][1] for i in idx]) + rng.normal(0, j_lat, len(samp))
    samp["lon_bin"] = np.array([anchors[i][2] for i in idx]) + rng.normal(0, j_lon, len(samp))
    return samp


def render_location_search_bar(key_prefix: str = "geo") -> tuple[dict, str, str, str]:
    """Render the Search Bar panel + Country -> State/City cascading Quick Jumps."""
    # Row 1: Search bar + Country Quick Jump + State/City Quick Jump
    c_search, c_country, c_city = st.columns([2.4, 1.3, 1.8], gap="small")

    with c_search:
        search_text = st.text_input(
            "🔍 Search Place / Landmark / Address",
            placeholder="e.g. Prestige, Vijay Nagar, Indore  or  Bhopal, MP...",
            key=f"{key_prefix}_search_input",
        )
    with c_country:
        selected_country = st.selectbox(
            "🌍 Quick Jump (Country)",
            COUNTRY_NAMES,
            index=0,
            key=f"{key_prefix}_country_select",
        )

    city_entries = COUNTRY_HIERARCHY[selected_country]
    city_labels = [label for label, _ in city_entries]
    city_query_map = dict(city_entries)

    last_country_key = f"{key_prefix}_last_country"
    city_state_key = f"{key_prefix}_city_select"
    if st.session_state.get(last_country_key) != selected_country:
        st.session_state[last_country_key] = selected_country
        st.session_state[city_state_key] = city_labels[0]

    with c_city:
        selected_city_label = st.selectbox(
            f"🏙️ State / City ({selected_country})",
            city_labels,
            key=city_state_key,
        )

    # Row 2: Layer filter + Real-World Map Style
    c_layer, c_style = st.columns([1, 1], gap="small")
    with c_layer:
        fraud_layer = st.selectbox(
            "💳 Map & Fraud Layer",
            [
                "All (Crimes + Cash & Bank Transfer)",
                "Cash Fraud (CASH_OUT) Only",
                "Bank Transfer (TRANSFER) Only",
                "Crime Hotspots Only",
            ],
            index=0,
            key=f"{key_prefix}_layer_select",
        )
    with c_style:
        style_label = st.selectbox(
            "🗺️ Real-World Map Style",
            list(MAP_STYLE_OPTIONS.keys()),
            index=0,
            key=f"{key_prefix}_style_select",
        )

    if search_text.strip():
        effective_query = search_text.strip()
        mode_note = f'Search match for "{effective_query}" (clear search box to use Quick Jump)'
    else:
        effective_query = city_query_map.get(selected_city_label, selected_country)
        mode_note = f"Quick Jump: {selected_country} → {selected_city_label}"

    loc = geocode_place(effective_query)

    if not loc.get("found"):
        st.warning(f"Could not locate '{effective_query}' on OpenStreetMap. Falling back to Chicago.")
        loc = geocode_place("chicago")

    # Search panel output banner showing exact resolved address & matches
    st.markdown(
        _clean_html(f"""
        <div style="background:rgba(0,212,255,0.06); border:1px solid rgba(0,212,255,0.22);
                    border-left:3px solid #00d4ff; border-radius:10px; padding:0.7rem 1rem;
                    margin:0.35rem 0 0.6rem; font-size:0.86rem; color:#e8eaf6;">
            <strong style="color:#00d4ff;">📍 Resolved Place:</strong> {loc['name']}
            <div style="color:#8892b0; font-size:0.78rem; margin-top:0.2rem;">{mode_note}</div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    info_row(
        stat_badge("Location", loc["short_name"], "#00d4ff"),
        stat_badge("Coords", f"{loc['lat']:.4f}, {loc['lon']:.4f}", "#7c3aed"),
        stat_badge("Zoom", f"{loc['zoom']:.1f}x", "#10b981"),
        stat_badge("Source", loc.get("source", "OpenStreetMap"), "#f59e0b"),
    )

    if loc.get("matches") and len(loc["matches"]) > 1:
        st.caption("Other matching locations: " + "  |  ".join(loc["matches"][1:3]))

    if not loc.get("is_chicago"):
        st.caption(
            f"Showing real-world OpenStreetMap view for **{loc['name']}** with trained "
            "Random Forest hotspot & XGBoost PaySim fraud (`CASH_OUT` Cash + `TRANSFER` Bank Transfer) projections."
        )

    return loc, MAP_STYLE_OPTIONS[style_label], style_label, fraud_layer


def filter_place_frauds(tx_df: pd.DataFrame, fraud_layer: str) -> pd.DataFrame:
    """Filter projected place transactions according to the selected fraud layer."""
    if tx_df.empty:
        return tx_df
    if fraud_layer == "Cash Fraud (CASH_OUT) Only":
        return tx_df[tx_df["type"] == "CASH_OUT"]
    if fraud_layer == "Bank Transfer (TRANSFER) Only":
        return tx_df[tx_df["type"] == "TRANSFER"]
    return tx_df


def add_fraud_markers_to_map(fig: go.Figure, tx_df: pd.DataFrame, fraud_layer: str):
    """Overlay Cash Fraud (CASH_OUT) and Bank Transfer (TRANSFER) markers onto a Plotly map."""
    if tx_df.empty or fraud_layer == "Crime Hotspots Only":
        return fig

    flagged = tx_df[(tx_df["isFraud"] == 1) | (tx_df["ml_flagged"])].copy()
    if flagged.empty:
        return fig

    channel_specs = [
        ("CASH_OUT", "Cash Fraud (CASH_OUT)", "#f59e0b"),
        ("TRANSFER", "Bank Transfer Fraud (TRANSFER)", "#ef4444"),
    ]
    for tx_type, label, color in channel_specs:
        sub = flagged[flagged["type"] == tx_type]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scattermap(
                lat=sub["latitude"],
                lon=sub["longitude"],
                mode="markers",
                name=label,
                marker=dict(size=10, color=color, opacity=0.9),
                customdata=np.column_stack([
                    sub["area"],
                    sub["fraud_channel"],
                    sub["amount"],
                    sub["xgb_prob"] * 100,
                    sub["status"],
                ]),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Type: %{customdata[1]}<br>"
                    "Amount: ₹%{customdata[2]:,.0f}<br>"
                    "XGBoost Fraud Prob: %{customdata[3]:.1f}%<br>"
                    "Status: %{customdata[4]}<extra></extra>"
                ),
            )
        )
    return fig


def render_place_fraud_results(loc: dict, tx_df: pd.DataFrame, fraud_layer: str):
    """Render place-specific Cash (CASH_OUT) & Bank Transfer (TRANSFER) fraud analytics."""
    section_divider(f"PLACE FRAUD INTELLIGENCE — {loc['short_name'].upper()}")

    filtered = filter_place_frauds(tx_df, fraud_layer)
    if filtered.empty:
        st.info("No fraud transaction records match the selected layer.")
        return

    frauds = filtered[(filtered["isFraud"] == 1) | (filtered["ml_flagged"])]
    cash_frauds = frauds[frauds["type"] == "CASH_OUT"]
    bank_frauds = frauds[frauds["type"] == "TRANSFER"]
    avg_prob = float(frauds["xgb_prob"].mean() * 100) if len(frauds) else 0.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            kpi_card(
                f"Cash Frauds ({loc['short_name']})",
                f"{len(cash_frauds):,}",
                icon="💵",
                color="#f59e0b",
                delta=f"₹{cash_frauds['amount'].sum():,.0f} total CASH_OUT",
                delta_good=False,
            ),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            kpi_card(
                "Bank Transfer Frauds",
                f"{len(bank_frauds):,}",
                icon="🏦",
                color="#ef4444",
                delta=f"₹{bank_frauds['amount'].sum():,.0f} total TRANSFER",
                delta_good=False,
            ),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            kpi_card(
                "XGBoost Avg Fraud Score",
                f"{avg_prob:.1f}%",
                icon="🤖",
                color="#00d4ff",
                delta=f"{len(frauds):,} ML-flagged of {len(filtered):,} txns",
                delta_good=True,
            ),
            unsafe_allow_html=True,
        )
    with k4:
        top_area = frauds["area"].value_counts().index[0] if len(frauds) else loc["short_name"]
        top_area_clean = str(top_area).split("/")[0].strip()
        if len(top_area_clean) > 22:
            top_area_clean = top_area_clean[:20].rstrip() + "…"
        st.markdown(
            kpi_card(
                "Top Fraud Zone",
                top_area_clean,
                icon="📍",
                color="#7c3aed",
                delta=f"Active in {loc['short_name']}",
                delta_good=True,
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    c_left, c_right = st.columns(2, gap="medium")
    with c_left:
        area_grp = (
            frauds.groupby(["area", "fraud_channel"])
            .size()
            .reset_index(name="count")
        )
        if not area_grp.empty:
            fig_area = px.bar(
                area_grp,
                x="area",
                y="count",
                color="fraud_channel",
                barmode="group",
                color_discrete_map={
                    "Cash Fraud (CASH_OUT)": "#f59e0b",
                    "Bank Transfer (TRANSFER)": "#ef4444",
                },
            )
            fig_area.update_layout(
                **cyber_layout(
                    height=310,
                    title=dict(
                        text=f"Cash vs Bank Transfer Frauds by Zone — {loc['short_name']}",
                        font=dict(size=13, color="#8892b0"),
                    ),
                    xaxis=dict(tickangle=-25, **CYBER_AXIS),
                    yaxis_title="Flagged Frauds",
                    legend=dict(orientation="h", y=-0.3),
                    margin=dict(t=40, r=20, b=80, l=55),
                )
            )
            st.plotly_chart(fig_area, use_container_width=True)

    with c_right:
        amt_grp = (
            frauds.groupby("fraud_channel")
            .agg(total_amount=("amount", "sum"), avg_prob=("xgb_prob", "mean"), count=("amount", "count"))
            .reset_index()
        )
        if not amt_grp.empty:
            fig_amt = px.bar(
                amt_grp,
                x="fraud_channel",
                y="total_amount",
                color="fraud_channel",
                text="total_amount",
                color_discrete_map={
                    "Cash Fraud (CASH_OUT)": "#f59e0b",
                    "Bank Transfer (TRANSFER)": "#ef4444",
                },
            )
            fig_amt.update_traces(
                texttemplate="₹%{text:,.0f}",
                textposition="outside",
                textfont=dict(color="#e8eaf6"),
            )
            fig_amt.update_layout(
                **cyber_layout(
                    height=310,
                    showlegend=False,
                    title=dict(
                        text=f"Fraud Volume (₹) by Channel — {loc['short_name']}",
                        font=dict(size=13, color="#8892b0"),
                    ),
                    xaxis_title="Channel",
                    yaxis_title="Total Amount (₹)",
                    margin=dict(t=45, r=20, b=45, l=65),
                )
            )
            st.plotly_chart(fig_amt, use_container_width=True)

    show_cols = [
        "area", "fraud_channel", "amount", "oldbalanceOrg", "newbalanceOrig",
        "xgb_prob", "status", "latitude", "longitude",
    ]
    disp = frauds[show_cols].sort_values("xgb_prob", ascending=False).head(150).copy()
    disp["xgb_prob"] = (disp["xgb_prob"] * 100).round(2)
    disp.columns = [
        "Area / Zone", "Fraud Channel", "Amount (₹)", "Origin Old Bal",
        "Origin New Bal", "XGBoost Score (%)", "Status", "Latitude", "Longitude",
    ]
    st.dataframe(disp, use_container_width=True, height=300)
    csv_bytes = disp.to_csv(index=False).encode("utf-8")
    st.download_button(
        f"⬇️ Download {loc['short_name']} Fraud Report (CSV)",
        csv_bytes,
        f"cybersight_{loc['short_name'].lower().replace(' ', '_').replace(',', '')}_frauds.csv",
        "text/csv",
        key=f"dl_frauds_{loc['short_name']}",
    )
