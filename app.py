"""
app.py - ML Dashboard (Brutalist Edition)
=========================================
Aplikasi Streamlit untuk melakukan antarmuka dan inferensi (prediksi).
Membaca model yang sudah dilatih dari folder models/:
1. KMeans Clustering (Segmentasi Mahasiswa)
2. Random Forest Regressor (Prediksi TMD & Anomali Residual)
"""

import os
import json
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
FITUR_TP = ["TP1", "TP2", "TP3", "TP4", "TP5", "TP6", "TP7", "TP8", "TP9"]
plt.style.use("default")

st.set_page_config(
    page_title="ANALISIS NILAI // ML DASHBOARD",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ======================================================
# BRUTALIST CSS
# ======================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:ital,wght@0,400;0,700;1,400&family=Space+Grotesk:wght@400;700;900&display=swap');

/* Terapkan font text secara aman tanpa merusak icon */
html, body, p, div, span, label, input, button, li, a {
    font-family: 'Space Mono', monospace;
}

/* KEMBALIKAN FONT ICON STREAMLIT AGAR TIDAK JADI TEKS */
.material-symbols-rounded, 
.material-icons, 
[data-testid="stIconMaterial"], 
[class*="icon"], 
[class*="Icon"] {
    font-family: 'Material Symbols Rounded', 'Material Icons', sans-serif !important;
}

h1, h2, h3, .big-title {
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 900 !important;
    letter-spacing: -1px;
    text-transform: uppercase;
}

/* App background */
.stApp {
    background-color: #F5F0E8;
}

/* SIDEBAR FIX */

[data-testid="stSidebar"] {
    background: #000 !important;
    border-right: 4px solid #000;
}

/* jangan pakai * */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div,
[data-testid="stSidebar"] label {
    color: #F5F0E8;
}

/* radio item */
[data-testid="stSidebar"] [role="radiogroup"] label {
    border: 2px solid #F5F0E8;
    padding: 10px 14px;
    margin-bottom: 8px;
    display: block;
    cursor: pointer;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
    border-radius: 0;
}

/* hover */
[data-testid="stSidebar"] [role="radiogroup"] label:hover,
[data-testid="stSidebar"] [role="radiogroup"] label:hover * {
    background: #FFE500;
    color: #000 !important;
}



/* hilangkan tooltip keyboard */
[data-testid="stTooltipContent"] {
    display: none !important;
}

[role="tooltip"] {
    display: none !important;
}

/* hilangkan ruang kosong atas radio */
[data-testid="stRadio"] {
    margin-top: -12px;
}

/* hilangkan label radio kosong */
[data-testid="stRadio"] > label {
    display: none !important;
}

/* Metric cards brutal */
div[data-testid="metric-container"] {
    background-color: #FFFFFF;
    border: 3px solid #000000;
    padding: 16px 20px;
    border-radius: 0px !important;
    box-shadow: 5px 5px 0px #000000;
}
div[data-testid="metric-container"] label {
    font-weight: 700 !important;
    text-transform: uppercase;
    font-size: 11px;
    letter-spacing: 2px;
    color: #555;
}
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-size: 2rem !important;
    font-weight: 900 !important;
    color: #000 !important;
}

/* Buttons brutal */
.stButton > button {
    background-color: #FFE500 !important;
    color: #000000 !important;
    border: 3px solid #000000 !important;
    border-radius: 0px !important;
    font-weight: 700 !important;
    font-size: 14px !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
    padding: 12px 24px !important;
    box-shadow: 4px 4px 0px #000000 !important;
    transition: all 0.1s !important;
    width: 100%;
}
.stButton > button:hover {
    transform: translate(2px, 2px) !important;
    box-shadow: 2px 2px 0px #000000 !important;
    background-color: #000000 !important;
    color: #FFE500 !important;
}
.stButton > button:active {
    transform: translate(4px, 4px) !important;
    box-shadow: 0px 0px 0px #000 !important;
}

/* Number inputs brutal */
.stNumberInput > div > div > input {
    border-top: 3px solid #000 !important;
    border-bottom: 3px solid #000 !important;
    border-left: 3px solid #000 !important;
    border-right: none !important;
    border-radius: 0px !important;
    background-color: #FFFFFF !important;
    font-weight: 700 !important;
    font-size: 16px !important;
    color: #000 !important;
}

/* Success/Error/Warning brutal */
.stAlert {
    border-radius: 0 !important;
    border: 3px solid #000 !important;
}
div[data-testid="stNotificationContentSuccess"] {
    background-color: #00FF88 !important;
    color: #000 !important;
    border-left: 8px solid #000 !important;
}
div[data-testid="stNotificationContentError"] {
    background-color: #FF3333 !important;
    color: #FFF !important;
    border-left: 8px solid #000 !important;
}
div[data-testid="stNotificationContentWarning"] {
    background-color: #FFE500 !important;
    color: #000 !important;
    border-left: 8px solid #000 !important;
}
div[data-testid="stNotificationContentInfo"] {
    background-color: #E8E0D0 !important;
    color: #000 !important;
    border-left: 8px solid #000 !important;
}

/* Dividers */
hr {
    border: 2px solid #000 !important;
    margin: 20px 0 !important;
}

/* Markdown text */
p, li {
    font-size: 14px;
    line-height: 1.7;
}

/* Selectbox brutal */
.stRadio > div {
    gap: 8px;
}

/* Caption style */
.stCaption {
    font-size: 11px !important;
    letter-spacing: 1px !important;
    text-transform: uppercase !important;
    border-top: 2px solid #000;
    padding-top: 8px !important;
    margin-top: 8px !important;
}

/* Brutal card helper class */
.brutal-card {
    background: #FFFFFF;
    border: 3px solid #000;
    box-shadow: 6px 6px 0 #000;
    padding: 20px;
    margin-bottom: 16px;
}
.brutal-tag {
    display: inline-block;
    background: #000;
    color: #FFE500;
    padding: 4px 12px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 10px;
}
.brutal-badge-green {
    display: inline-block;
    background: #00FF88;
    color: #000;
    padding: 4px 12px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    border: 2px solid #000;
}
.brutal-badge-red {
    display: inline-block;
    background: #FF3333;
    color: #FFF;
    padding: 4px 12px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    border: 2px solid #000;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# HELPER: Load models & info
# ============================================================
@st.cache_resource
def load_models():
    models = {}
    models["kmeans"] = joblib.load(os.path.join(MODELS_DIR, "kmeans_model.joblib"))
    models["scaler_kmeans"] = joblib.load(os.path.join(MODELS_DIR, "scaler_kmeans.joblib"))
    with open(os.path.join(MODELS_DIR, "kmeans_info.json")) as f:
        models["kmeans_info"] = json.load(f)
    # Regression & Stats
    models["regression"] = joblib.load(os.path.join(MODELS_DIR, "regression_model.joblib"))
    with open(os.path.join(MODELS_DIR, "regression_info.json")) as f:
        models["regression_info"] = json.load(f)
    return models


def jelaskan_anomali_zscore(input_values, feature_stats):
    z_scores = {}
    for feature, value in input_values.items():
        mean = feature_stats[feature]["mean"]
        std = feature_stats[feature]["std"]
        z_scores[feature] = (value - mean) / std if std != 0 else 0

    most_deviated = sorted(z_scores.items(), key=lambda x: abs(x[1]), reverse=True)
    penjelasan = []
    for feature, z in most_deviated[:3]:
        if abs(z) > 1.5:
            arah = "DI ATAS" if z > 0 else "DI BAWAH"
            penjelasan.append(f"▸ **{feature}** menyimpang **{abs(z):.1f}σ {arah}** rata-rata kelas.")
    if not penjelasan:
        penjelasan.append("▸ Kombinasi nilai secara keseluruhan yang sangat langka di populasi.")
    return "\n\n".join(penjelasan), z_scores


def get_cluster_explanation(cluster_id, cluster_info):
    info = cluster_info[str(cluster_id)]
    rank = info.get("rank", -1)
    tp_mean = info["tp_avg_mean"]
    tmd_mean = info["tmd_mean"]
    if rank == 0:
        return "HIGH PERFORMER", f"Rata-rata TP: {tp_mean:.1f} | Rata-rata TMD: {tmd_mean:.1f}", "success"
    else:
        return "PERLU PERHATIAN", f"Rata-rata TP: {tp_mean:.1f} | Rata-rata TMD: {tmd_mean:.1f}", "warning"


def brutal_chart_style(ax):
    """Apply brutalist style to a matplotlib axes."""
    ax.set_facecolor("#FFFFFF")
    for spine in ax.spines.values():
        spine.set_linewidth(2.5)
        spine.set_color("#000")
    ax.tick_params(colors="#000", width=2)
    ax.xaxis.label.set_color("#000")
    ax.yaxis.label.set_color("#000")
    ax.title.set_color("#000")
    ax.title.set_fontweight("bold")
    ax.title.set_fontsize(13)
    ax.grid(axis="both", color="#000", linestyle="--", linewidth=0.5, alpha=0.3)


def input_tp_values(key_prefix=""):
    values = []
    st.markdown('<div class="brutal-tag">INPUT: Nilai TP1 → TP9</div>', unsafe_allow_html=True)
    for row_start in range(0, 9, 3):
        cols = st.columns(3)
        for i, col in enumerate(cols):
            tp_name = FITUR_TP[row_start + i]
            with col:
                val = st.number_input(tp_name, min_value=0.0, max_value=120.0, value=80.0, step=1.0, key=f"{key_prefix}_{tp_name}")
                values.append(val)
    return values


# ============================================================
# PAGE: Home
# ============================================================
def page_home(models):
    # Header brutal
    st.markdown("""
    <div style="background:#000; color:#FFE500; padding:32px; margin-bottom:24px; border:4px solid #000; box-shadow:8px 8px 0 #FF3333;">
        <div style="font-size:13px; letter-spacing:4px; font-weight:700; margin-bottom:8px;">MACHINE LEARNING // DEPLOYMENT</div>
        <div style="font-size:42px; font-weight:900; line-height:1.1; font-family:'Space Grotesk',sans-serif;">ANALISIS NILAI<br>MAHASISWA<br>PRAKTIKUM</div>
        <div style="font-size:13px; letter-spacing:2px; margin-top:16px; color:#AAA;">3 MODELS · SCIKIT-LEARN · STREAMLIT</div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3, gap="medium")
    with col1:
        st.markdown("""<div class="brutal-card">
            <div class="brutal-tag">MODEL 01</div>
            <h3 style="font-size:22px; margin:8px 0;">CLUSTERING</h3>
            <p>Mengelompokkan profil mahasiswa berdasarkan pola nilai tugas harian (TP1–TP9).</p>
            <hr/>
            <p><b>ALGO:</b> KMeans (k=2)<br><b>INPUT:</b> TP1–TP9</p>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class="brutal-card" style="box-shadow:6px 6px 0 #FFE500;">
            <div class="brutal-tag">MODEL 02</div>
            <h3 style="font-size:22px; margin:8px 0;">REGRESI</h3>
            <p>Memprediksi nilai ujian akhir (TMD) berdasarkan performa tugas mingguan.</p>
            <hr/>
            <p><b>ALGO:</b> Random Forest<br><b>R²:</b> {models['regression_info']['r2_score']:.2f}</p>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""<div class="brutal-card" style="box-shadow:6px 6px 0 #FF3333;">
            <div class="brutal-tag">MODEL 03</div>
            <h3 style="font-size:22px; margin:8px 0;">ANOMALI</h3>
            <p>Mendeteksi mahasiswa dengan pola nilai mencurigakan menggunakan analisis residual regresi.</p>
            <hr/>
            <p><b>ALGO:</b> Residual Analysis<br><b>INPUT:</b> TP1–TP9 + TMD</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="brutal-tag">STATS DATASET</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("TOTAL MAHASISWA", str(models["regression_info"]["data_points"]))
    m2.metric("FITUR INPUT", "9 TP")
    m3.metric("TARGET OUTPUT", "TMD")
    m4.metric("AKURASI (R²)", f"{models['regression_info']['r2_score'] * 100:.0f}%")


# ============================================================
# PAGE: KMeans Clustering
# ============================================================
def page_clustering(models):
    st.markdown("""
    <div style="background:#000; color:#FFE500; padding:20px 28px; border:4px solid #000; box-shadow:6px 6px 0 #FFE500; margin-bottom:24px;">
        <div style="font-size:11px; letter-spacing:4px; margin-bottom:4px;">MODEL 01</div>
        <div style="font-size:30px; font-weight:900; font-family:'Space Grotesk',sans-serif;">SEGMENTASI MAHASISWA</div>
    </div>
    """, unsafe_allow_html=True)

    col_input, col_result = st.columns([1, 1.3], gap="large")

    with col_input:
        st.markdown('<div class="brutal-card">', unsafe_allow_html=True)
        tp_values = input_tp_values(key_prefix="cluster")
        st.markdown('<div class="brutal-tag" style="margin-top:16px;">NILAI UJIAN (TMD)</div>', unsafe_allow_html=True)
        tmd_value = st.number_input("Nilai TMD", min_value=0.0, max_value=120.0, value=80.0, step=1.0, key="cluster_tmd", label_visibility="collapsed")
        st.markdown("<br>", unsafe_allow_html=True)
        predict_btn = st.button("▶ IDENTIFIKASI PROFIL", key="btn_cluster")
        st.markdown('</div>', unsafe_allow_html=True)

    with col_result:
        if predict_btn:
            kmeans = models["kmeans"]
            scaler = models["scaler_kmeans"]
            info = models["kmeans_info"]
            
            input_df = pd.DataFrame([tp_values + [tmd_value]], columns=FITUR_TP + ["TMD"])
            X_scaled = scaler.transform(input_df)
            cluster = kmeans.predict(X_scaled)[0]
            kategori, desc, alert_type = get_cluster_explanation(cluster, info["clusters"])

            if alert_type == "success":
                st.markdown(f"""<div class="brutal-card" style="background:#00FF88; box-shadow:6px 6px 0 #000;">
                    <div style="font-size:11px; letter-spacing:3px; font-weight:700;">CLUSTER {cluster} TERIDENTIFIKASI</div>
                    <div style="font-size:28px; font-weight:900; margin:8px 0; font-family:'Space Grotesk',sans-serif;">{kategori}</div>
                    <div style="font-size:13px;">{desc}</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""<div class="brutal-card" style="background:#FFE500; box-shadow:6px 6px 0 #000;">
                    <div style="font-size:11px; letter-spacing:3px; font-weight:700;">CLUSTER {cluster} TERIDENTIFIKASI</div>
                    <div style="font-size:28px; font-weight:900; margin:8px 0; font-family:'Space Grotesk',sans-serif;">{kategori}</div>
                    <div style="font-size:13px;">{desc}</div>
                </div>""", unsafe_allow_html=True)
                
            tp_avg_input = np.mean(tp_values)
            st.markdown(f"""
            <div style="margin-top:16px; padding:12px 16px; border:3px solid #000; background:#FFF; display:flex; justify-content:space-between; align-items:center;">
                <span style="font-size:13px; font-weight:700; letter-spacing:1px;">RATA-RATA TP INPUT ANDA:</span>
                <span style="font-size:20px; font-weight:900; font-family:'Space Grotesk',sans-serif;">{tp_avg_input:.1f}</span>
            </div>
            """, unsafe_allow_html=True)

            st.markdown('<div class="brutal-tag" style="margin-top:16px;">VS RATA-RATA CLUSTER</div>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(8, 3.5))
            features_chart = FITUR_TP + ["TMD"]
            x = np.arange(len(features_chart))
            w = 0.35
            cluster_means = [info["clusters"][str(cluster)]["mean_values"][f] for f in features_chart]
            user_values = tp_values + [tmd_value]
            ax.bar(x - w/2, user_values, w, label="MAHASISWA INI", color="#FFE500", edgecolor="#000", linewidth=2)
            ax.bar(x + w/2, cluster_means, w, label=f"AVG CLUSTER {cluster}", color="#000", edgecolor="#000", linewidth=2)
            ax.set_xticks(x)
            ax.set_xticklabels(features_chart, fontsize=10, fontweight="bold")
            ax.set_ylim(0, 130)
            ax.legend(frameon=True, fancybox=False, edgecolor="#000", facecolor="#F5F0E8", fontsize=10)
            fig.patch.set_facecolor("#F5F0E8")
            brutal_chart_style(ax)
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.markdown("""<div class="brutal-card" style="text-align:center; padding:40px;">
                <div style="font-size:48px;">📊</div>
                <div style="font-size:13px; letter-spacing:2px; font-weight:700; margin-top:12px;">MASUKKAN NILAI DAN KLIK TOMBOL</div>
            </div>""", unsafe_allow_html=True)


# ============================================================
# PAGE: Regression
# ============================================================
def page_regression(models):
    info = models["regression_info"]
    st.markdown(f"""
    <div style="background:#000; color:#FFE500; padding:20px 28px; border:4px solid #000; box-shadow:6px 6px 0 #FF3333; margin-bottom:24px;">
        <div style="font-size:11px; letter-spacing:4px; margin-bottom:4px;">MODEL 02 — R²: {info['r2_score']} | MSE: {info['mse']}</div>
        <div style="font-size:30px; font-weight:900; font-family:'Space Grotesk',sans-serif;">PREDIKSI NILAI UJIAN (TMD)</div>
        <div style="font-size:11px; letter-spacing:2px; margin-top:8px; opacity:0.7;">ALGO: RANDOM FOREST REGRESSOR</div>
    </div>
    """, unsafe_allow_html=True)

    col_input, col_result = st.columns([1, 1.3], gap="large")

    with col_input:
        st.markdown('<div class="brutal-card">', unsafe_allow_html=True)
        tp_values = input_tp_values(key_prefix="reg")
        st.markdown("<br>", unsafe_allow_html=True)
        predict_btn = st.button("▶ PREDIKSI NILAI TMD", key="btn_reg")
        st.markdown('</div>', unsafe_allow_html=True)

    with col_result:
        if predict_btn:
            model = models["regression"]
            
            input_df = pd.DataFrame([tp_values], columns=FITUR_TP)
            tmd_pred = max(0, model.predict(input_df)[0])

            if tmd_pred >= 80:
                bg, lbl = "#00FF88", "SANGAT BAIK"
            elif tmd_pred >= 60:
                bg, lbl = "#FFE500", "CUKUP"
            else:
                bg, lbl = "#FF3333", "RENDAH — PERLU INTERVENSI"

            st.markdown(f"""<div class="brutal-card" style="background:{bg}; box-shadow:6px 6px 0 #000;">
                <div style="font-size:11px; letter-spacing:3px; font-weight:700;">ESTIMASI NILAI TMD</div>
                <div style="font-size:56px; font-weight:900; font-family:'Space Grotesk',sans-serif; line-height:1;">{tmd_pred:.0f}</div>
                <div style="font-size:13px; font-weight:700; letter-spacing:2px; margin-top:4px;">STATUS: {lbl}</div>
            </div>""", unsafe_allow_html=True)

            st.markdown('<div class="brutal-tag" style="margin-top:16px;">KONTRIBUSI TIAP MODUL TP</div>', unsafe_allow_html=True)
            importances = info["feature_importances"]
            imp_df = pd.DataFrame({"Fitur": list(importances.keys()), "Importance": list(importances.values())})
            imp_df = imp_df.sort_values(by="Importance", ascending=True)
            mean_imp = imp_df["Importance"].mean()

            fig, ax = plt.subplots(figsize=(8, 3.5))
            colors = ["#000" if v >= mean_imp else "#CCC" for v in imp_df["Importance"]]
            bars = ax.barh(imp_df["Fitur"], imp_df["Importance"], color=colors, edgecolor="#000", linewidth=2)
            ax.axvline(x=mean_imp, color="#FF3333", linewidth=2.5, linestyle="--", label=f"Rata-rata ({mean_imp:.3f})")
            ax.set_xlabel("FEATURE IMPORTANCE", fontweight="bold")
            ax.legend(frameon=True, fancybox=False, edgecolor="#000", facecolor="#F5F0E8", fontsize=9)
            fig.patch.set_facecolor("#F5F0E8")
            brutal_chart_style(ax)
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.markdown("""<div class="brutal-card" style="text-align:center; padding:40px;">
                <div style="font-size:48px;">📈</div>
                <div style="font-size:13px; letter-spacing:2px; font-weight:700; margin-top:12px;">MASUKKAN NILAI DAN KLIK TOMBOL</div>
            </div>""", unsafe_allow_html=True)


# ============================================================
# PAGE: Anomaly Detection (Residual-Based)
# ============================================================
def page_anomaly(models):
    reg_info = models["regression_info"]

    st.markdown("""
    <div style="background:#FF3333; color:#FFF; padding:20px 28px; border:4px solid #000; box-shadow:6px 6px 0 #000; margin-bottom:24px;">
        <div style="font-size:11px; letter-spacing:4px; margin-bottom:4px;">MODEL 03 — RESIDUAL ANALYSIS</div>
        <div style="font-size:30px; font-weight:900; font-family:'Space Grotesk',sans-serif;">DETEKSI ANOMALI & KECURANGAN</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="brutal-card" style="background:#FFF9E6; margin-bottom:16px; font-size:13px;">
    <b>CARA KERJA:</b> Model memprediksi TMD berdasarkan TP1–TP9 kamu, lalu membandingkan dengan TMD asli.
    Jika selisihnya terlalu besar → anomali (pola tidak wajar).
    </div>""", unsafe_allow_html=True)

    col_input, col_result = st.columns([1, 1.3], gap="large")

    with col_input:
        st.markdown('<div class="brutal-card">', unsafe_allow_html=True)
        tp_values = input_tp_values(key_prefix="anomaly")
        st.markdown('<div class="brutal-tag" style="margin-top:16px;">NILAI TMD ASLI</div>', unsafe_allow_html=True)
        tmd_value = st.number_input("Nilai TMD", min_value=0.0, max_value=120.0, value=80.0, step=1.0, key="anomaly_tmd")
        st.markdown("<br>", unsafe_allow_html=True)
        predict_btn = st.button("▶ ANALISIS KEJANGGALAN", key="btn_anomaly")
        st.markdown('</div>', unsafe_allow_html=True)

    with col_result:
        if predict_btn:
            rf_model = models["regression"]
            info = models["regression_info"]
            
            input_df = pd.DataFrame([tp_values], columns=FITUR_TP)
            tmd_predicted = rf_model.predict(input_df)[0]
            tmd_predicted = max(0, tmd_predicted)

            # Hitung residual (selisih aktual vs prediksi)
            residual = tmd_value - tmd_predicted
            abs_residual = abs(residual)

            # Threshold: 2× residual_std dari training
            threshold = 2.0 * reg_info["residual_std"]
            is_anomaly = abs_residual > threshold

            tp_avg = np.mean(tp_values)
            tmd_pop_mean = reg_info["feature_stats"]["TMD"]["mean"]
            tp_pop_avg = np.mean([reg_info["feature_stats"][f]["mean"] for f in FITUR_TP])

            # Tampilkan ringkasan angka
            c1, c2, c3 = st.columns(3)
            c1.metric("TMD KAMU", f"{tmd_value:.0f}")
            c2.metric("TMD PREDIKSI", f"{tmd_predicted:.1f}")
            c3.metric("SELISIH", f"{abs_residual:.1f}", delta=f"Threshold: {threshold:.1f}",
                      delta_color="inverse" if is_anomaly else "normal")

            st.markdown("<br>", unsafe_allow_html=True)

            if not is_anomaly:
                st.markdown(f"""<div class="brutal-card" style="background:#00FF88; box-shadow:6px 6px 0 #000;">
                    <div style="font-size:11px; letter-spacing:3px;">STATUS TERDETEKSI</div>
                    <div style="font-size:36px; font-weight:900; font-family:'Space Grotesk',sans-serif;">✅ NORMAL</div>
                    <div style="font-size:13px; margin-top:8px;">Selisih TMD aktual vs prediksi = <b>{abs_residual:.1f} poin</b> — masih dalam batas wajar (threshold: {threshold:.1f}).</div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""<div class="brutal-card" style="background:#FF3333; color:#FFF; box-shadow:6px 6px 0 #000;">
                    <div style="font-size:11px; letter-spacing:3px;">STATUS TERDETEKSI</div>
                    <div style="font-size:36px; font-weight:900; font-family:'Space Grotesk',sans-serif;">🚨 ANOMALI!</div>
                    <div style="font-size:13px; margin-top:8px;">Selisih TMD aktual vs prediksi = <b>{abs_residual:.1f} poin</b> — melebihi threshold {threshold:.1f} poin.</div>
                </div>""", unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                # Deteksi arah anomali
                if residual < 0:
                    # TMD aktual JAUH DI BAWAH prediksi → TP bagus tapi TMD jeblok
                    st.markdown(f"""<div class="brutal-card" style="background:#FFE500; box-shadow:4px 4px 0 #000;">
                        <div class="brutal-tag">INDIKASI</div>
                        <div style="font-size:16px; font-weight:700; margin-top:8px;">JOKI TUGAS / PLAGIASI</div>
                        <div style="font-size:13px; margin-top:4px;">TP kamu memprediksi TMD sekitar <b>{tmd_predicted:.0f}</b>,
                        tapi nilai TMD asli hanya <b>{tmd_value:.0f}</b> — <b>{abs_residual:.0f} poin lebih rendah</b> dari yang seharusnya.
                        Mahasiswa seperti ini biasanya tidak memahami materi meski tugasnya bagus.</div>
                    </div>""", unsafe_allow_html=True)
                else:
                    # TMD aktual JAUH DI ATAS prediksi → TP jelek tapi TMD tinggi
                    st.markdown(f"""<div class="brutal-card" style="background:#FFE500; box-shadow:4px 4px 0 #000;">
                        <div class="brutal-tag">INDIKASI</div>
                        <div style="font-size:16px; font-weight:700; margin-top:8px;">KECURANGAN UJIAN</div>
                        <div style="font-size:13px; margin-top:4px;">TP kamu memprediksi TMD sekitar <b>{tmd_predicted:.0f}</b>,
                        tapi nilai TMD asli mencapai <b>{tmd_value:.0f}</b> — <b>{abs_residual:.0f} poin lebih tinggi</b> dari yang seharusnya.</div>
                    </div>""", unsafe_allow_html=True)

                # Z-Score breakdown
                st.markdown('<div class="brutal-tag" style="margin-top:16px;">DETAIL PENYIMPANGAN (Z-SCORE)</div>', unsafe_allow_html=True)
                input_dict = dict(zip(FITUR_TP, tp_values))
                input_dict["TMD"] = tmd_value
                penjelasan, z_scores = jelaskan_anomali_zscore(input_dict, reg_info["feature_stats"])
                st.markdown(f'<div class="brutal-card" style="background:#FFF5F5; font-size:13px;">{penjelasan}</div>', unsafe_allow_html=True)

            # Visualisasi
            st.markdown('<div class="brutal-tag" style="margin-top:16px;">GRAFIK ANALISIS</div>', unsafe_allow_html=True)

            fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
            fig.patch.set_facecolor("#F5F0E8")

            # Chart 1: Aktual vs Prediksi (gauge-style bar)
            ax1 = axes[0]
            bar_color = "#FF3333" if is_anomaly else "#00CC88"
            ax1.bar(["TMD Prediksi", "TMD Aktual"], [tmd_predicted, tmd_value],
                    color=["#000", bar_color], edgecolor="#000", linewidth=2, width=0.5)
            ax1.axhline(y=tmd_predicted, color="#888", linestyle="--", linewidth=1.5, label=f"Prediksi: {tmd_predicted:.1f}")
            ax1.set_ylim(0, 130)
            ax1.set_ylabel("NILAI", fontweight="bold")
            ax1.set_title("AKTUAL vs PREDIKSI TMD", fontweight="bold")
            ax1.legend(fontsize=8, fancybox=False, edgecolor="#000", facecolor="#F5F0E8", title="KETERANGAN", title_fontsize=9, framealpha=1)
            brutal_chart_style(ax1)

            # Anotasi selisih
            ymin, ymax = min(tmd_predicted, tmd_value), max(tmd_predicted, tmd_value)
            ax1.annotate("", xy=(1, tmd_value), xytext=(1, tmd_predicted),
                        arrowprops=dict(arrowstyle="<->", color="#FF3333" if is_anomaly else "#555", lw=2))
            ax1.text(1.28, (ymin + ymax) / 2, f"Δ{abs_residual:.0f}",
                    color="#FF3333" if is_anomaly else "#555", fontweight="bold", fontsize=11, va="center")

            # Chart 2: Posisi mahasiswa di scatter
            ax2 = axes[1]
            dot_color = "#FF3333" if is_anomaly else "#00CC88"
            dot_marker = "X" if is_anomaly else "o"
            ax2.scatter(tp_avg, tmd_value, c=dot_color, marker=dot_marker, s=250, zorder=5, edgecolors="#000", linewidths=2, label="Mahasiswa Ini")
            ax2.axhline(y=tmd_pop_mean, color="#FF3333", linestyle="--", linewidth=1.5, label=f"Avg TMD Kelas ({tmd_pop_mean:.0f})")
            ax2.axvline(x=tp_pop_avg, color="#3333FF", linestyle=":", linewidth=1.5, label=f"Avg TP Kelas ({tp_pop_avg:.0f})")
            ax2.fill_between([tp_pop_avg, 120], 0, tmd_pop_mean, alpha=0.07, color="#FF3333")
            ax2.fill_between([0, tp_pop_avg], tmd_pop_mean, 130, alpha=0.07, color="#FF3333")
            ax2.set_xlabel("RATA-RATA TP", fontweight="bold")
            ax2.set_ylabel("NILAI TMD", fontweight="bold")
            ax2.set_title("PETA POSISI MAHASISWA", fontweight="bold")
            ax2.set_xlim(0, 120)
            ax2.set_ylim(0, 130)
            ax2.legend(fontsize=8, fancybox=False, edgecolor="#000", facecolor="#F5F0E8", scatterpoints=1, markerscale=0.4, title="KETERANGAN", title_fontsize=9, framealpha=1)
            brutal_chart_style(ax2)

            plt.tight_layout()
            st.pyplot(fig)

            st.caption(f"THRESHOLD ANOMALI: selisih > {threshold:.1f} poin (= 2× std residual dari data training)")
        else:
            st.markdown("""<div class="brutal-card" style="text-align:center; padding:40px;">
                <div style="font-size:48px;">🔍</div>
                <div style="font-size:13px; letter-spacing:2px; font-weight:700; margin-top:12px;">MASUKKAN NILAI DAN KLIK TOMBOL</div>
            </div>""", unsafe_allow_html=True)


# ============================================================
# MAIN
# ============================================================
def main():
    if not os.path.exists(MODELS_DIR):
        st.error("❌ Folder `models/` tidak ditemukan! Jalankan `python3 train_models.py` terlebih dahulu.")
        return

    try:
        models = load_models()
    except Exception as e:
        st.error(f"❌ Gagal load model: {e}")
        if "feature_stats" in str(e) or "feature_importances" in str(e):
            st.info("💡 Jalankan ulang `python3 train_models.py` untuk update model terbaru.")
        return

    # Sidebar
    with st.sidebar:
        st.markdown("""
        <div style="padding:20px 0; border-bottom: 3px solid #F5F0E8; margin-bottom: 20px;">
            <div style="font-size:10px; letter-spacing:4px; color:#AAA;">ML DEPLOYMENT v2.0</div>
            <div style="font-size:20px; font-weight:900; color:#FFE500; font-family:'Space Grotesk',sans-serif; margin-top:4px;">NILAI<br>PRAKTIKUM</div>
        </div>
        """, unsafe_allow_html=True)

        page = st.radio("Menu:", [
            "— HOME",
            "01 / CLUSTERING",
            "02 / REGRESI",
            "03 / ANOMALI",
        ], label_visibility="collapsed")

        st.markdown("""
        <div style="position:fixed; bottom:20px; font-size:10px; color:#666; letter-spacing:1px;">
            SCIKIT-LEARN · STREAMLIT<br>
            KMeans · RandomForest
        </div>
        """, unsafe_allow_html=True)

    if page == "— HOME":
        page_home(models)
    elif page == "01 / CLUSTERING":
        page_clustering(models)
    elif page == "02 / REGRESI":
        page_regression(models)
    elif page == "03 / ANOMALI":
        page_anomaly(models)


if __name__ == "__main__":
    main()
