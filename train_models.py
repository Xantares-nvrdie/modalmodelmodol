"""
train_models.py
===============
Script untuk melatih dan menyimpan 2 model ML utama:
1. KMeans Clustering (Segmentasi Mahasiswa berdasarkan TP1-TP9 + TMD)
2. Random Forest Regressor (Prediksi Nilai TMD berdasarkan TP1-TP9)
   - Digunakan juga untuk Analisis Residual (Deteksi Anomali)

Jalankan script ini SEKALI untuk menghasilkan file model di folder models/.
Setelah itu, app.py (Streamlit) bisa langsung load model tanpa perlu training ulang.
"""

import os
import io
import json
import ssl
import urllib.request
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split

RANDSEED = 42
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def _download_csv(url, save_path=None):
    """Download CSV from URL, handling macOS SSL certificate issues."""
    try:
        # Coba dengan certifi dulu jika tersedia
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        # Fallback: skip SSL verification (OK untuk Google Drive public files)
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, context=ctx) as response:
        data = response.read().decode("utf-8")
        
    df = pd.read_csv(io.StringIO(data))
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path, index=False)
    return df

def load_data(file_path, file_id, dataset_name):
    try:
        if os.path.exists(file_path):
            print(f"📁 Membaca {dataset_name} dari lokal ({file_path})...")
            return pd.read_csv(file_path)
        else:
            raise FileNotFoundError("File lokal tidak ditemukan.")
    except Exception as e:
        print(f"⚠️ Lokal gagal ({e}). Mengunduh {dataset_name} dari Google Drive...")
        url = f"https://drive.google.com/uc?id={file_id}"
        return _download_csv(url, save_path=file_path)

def download_data():
    """Load dataset dari lokal (folder data/), fallback ke Google Drive jika gagal."""
    print("📥 Menyiapkan datasets...")

    tp_path = os.path.join(DATA_DIR, "data_tp.csv")
    tmd_path = os.path.join(DATA_DIR, "data_tmd.csv")

    # Dataset 1: Nilai TP1-TP9
    data = load_data(tp_path, "1_-JxGIRz9wC0jM_pQfRnGm2wbqIafGsA", "Dataset TP")
    if "Nama" in data.columns and "Nama & NIM" not in data.columns:
        data = data.rename(columns={"Nama": "Nama & NIM"})
    data = data.fillna(0)
    print(f"  ✅ Dataset TP siap: {len(data)} mahasiswa")

    # Dataset 2: Nilai TMD
    data_tmd = load_data(tmd_path, "1BQOhAQjQu4kGDQqoSUJMwwcv-4z6CoiB", "Dataset TMD")
    if "Nama" in data_tmd.columns and "Nama & NIM" not in data_tmd.columns:
        data_tmd = data_tmd.rename(columns={"Nama": "Nama & NIM"})
    data_tmd = data_tmd.fillna(0)
    print(f"  ✅ Dataset TMD siap: {len(data_tmd)} mahasiswa")

    return data, data_tmd


def train_kmeans(data_full, fitur_tp):
    """Train KMeans Clustering model."""
    print("\n🔹 Training KMeans Clustering...")

    fitur_clustering = fitur_tp + ["TMD"]
    X = data_full[fitur_clustering]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Menentukan k_optimal menggunakan silhouette score (seperti di notebook)
    best_k = 2
    best_score = -1
    for k in range(2, 11):
        kmeans_temp = KMeans(n_clusters=k, random_state=RANDSEED, n_init=10)
        labels = kmeans_temp.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)
        print(f"  k={k}, Silhouette Score: {score:.4f}")
        if score > best_score:
            best_score = score
            best_k = k

    print(f"  🏆 Optimal k = {best_k} (Silhouette Score: {best_score:.4f})")

    # Train final model
    kmeans = KMeans(n_clusters=best_k, random_state=RANDSEED, n_init=10)
    kmeans.fit(X_scaled)
    print(f"  Inertia: {kmeans.inertia_:.2f}")

    # Simpan model dan scaler
    joblib.dump(kmeans, os.path.join(MODELS_DIR, "kmeans_model.joblib"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler_kmeans.joblib"))

    # Hitung rata-rata tiap fitur untuk profil cluster
    data_full["Cluster"] = kmeans.labels_
    data_full["TP_Avg"] = data_full[fitur_tp].mean(axis=1)

    # Simpan info cluster (termasuk mean TP_Avg dan TMD per cluster)
    cluster_info = {}
    for c in range(best_k):
        cluster_data = data_full[data_full["Cluster"] == c]
        cluster_info[str(c)] = {
            "count": int(len(cluster_data)),
            "tp_avg_mean": float(f"{cluster_data['TP_Avg'].mean():.2f}"),
            "tmd_mean": float(f"{cluster_data['TMD'].mean():.2f}"),
            "mean_values": {col: float(f"{cluster_data[col].mean():.2f}") for col in fitur_clustering},
        }

    # Tentukan cluster mana yang "lebih tinggi" performa-nya
    cluster_tmd_sorted = sorted(cluster_info.items(), key=lambda x: x[1]["tmd_mean"], reverse=True)
    for rank, (c_id, _) in enumerate(cluster_tmd_sorted):
        cluster_info[c_id]["rank"] = rank  # 0 = cluster performa tertinggi

    with open(os.path.join(MODELS_DIR, "kmeans_info.json"), "w") as f:
        json.dump(
            {"optimal_k": best_k, "silhouette_score": float(f"{best_score:.4f}"), "clusters": cluster_info},
            f, indent=2,
        )

    print("  ✅ KMeans model saved!")
    return kmeans, scaler


def train_random_forest(data, data_tmd, fitur_tp):
    """Train Random Forest Regressor untuk prediksi nilai TMD."""
    print("\n🔹 Training Random Forest Regressor...")

    # Merge datasets
    data_regression = pd.merge(data, data_tmd, on="Nama & NIM")
    print(f"  Data points for regression: {len(data_regression)}")

    X_reg = data_regression[fitur_tp]
    y_reg = data_regression["TMD"]

    # Pisahkan data Training (80%) dan Testing (20%)
    X_train, X_test, y_train, y_test = train_test_split(X_reg, y_reg, test_size=0.2, random_state=RANDSEED)
    print(f"  Data Training: {len(X_train)} | Data Testing: {len(X_test)}")

    # Train model (RandomForest untuk R² lebih tinggi dibanding LinearRegression)
    model = RandomForestRegressor(
        n_estimators=100, max_depth=5, random_state=RANDSEED
    )
    model.fit(X_train, y_train)

    # Evaluate menggunakan Data Testing
    y_pred_test = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred_test)
    r2 = r2_score(y_test, y_pred_test)
    print(f"  MSE (Test Set): {mse:.2f}")
    print(f"  R² Score (Test Set): {r2:.2f}")

    # Simpan model
    joblib.dump(model, os.path.join(MODELS_DIR, "regression_model.joblib"))

    # Simpan info regresi (feature importances untuk RandomForest)
    importances = {fitur_tp[i]: float(f"{model.feature_importances_[i]:.4f}") for i in range(len(fitur_tp))}
    
    # Residuals dihitung dari Testing Set sebagai basis threshold anomali dunia nyata
    residuals = np.abs(y_test - y_pred_test)
    
    # Hitung statistik populasi untuk Z-Score di UI
    fitur_anomali = fitur_tp + ["TMD"]
    feature_stats = {}
    for col in fitur_anomali:
        feature_stats[col] = {
            "mean": float(f"{data_regression[col].mean():.4f}"),
            "std": float(f"{data_regression[col].std():.4f}")
        }
        
    regression_info = {
        "mse": float(f"{mse:.2f}"),
        "r2_score": float(f"{r2:.2f}"),
        "model_type": "RandomForestRegressor",
        "feature_importances": importances,
        "data_points": int(len(data_regression)),
        "residual_std": float(f"{residuals.std():.4f}"),
        "residual_mean": float(f"{residuals.mean():.4f}"),
        "feature_stats": feature_stats,
    }
    with open(os.path.join(MODELS_DIR, "regression_info.json"), "w") as f:
        json.dump(regression_info, f, indent=2)

    print("  ✅ Regression model saved!")
    return model, data_regression



def main():
    # Buat folder models jika belum ada
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Fitur TP
    fitur_tp = ["TP1", "TP2", "TP3", "TP4", "TP5", "TP6", "TP7", "TP8", "TP9"]

    # 1. Download data
    data, data_tmd = download_data()

    # Gabungkan data untuk semua training agar sinkron
    data_full = pd.merge(data, data_tmd, on="Nama & NIM")

    # 2. Train KMeans
    train_kmeans(data_full, fitur_tp)

    # 3. Train Random Forest (model regresi pakai fungsi aslinya, data dipisah lagi secara logikal di dalamnya)
    _, data_regression = train_random_forest(data, data_tmd, fitur_tp)

    print("\n============================================================")
    print("🎉 Semua model berhasil dilatih dan disimpan!")
    print(f"📁 Model tersimpan di: {MODELS_DIR}")
    print("============================================================")


if __name__ == "__main__":
    main()
