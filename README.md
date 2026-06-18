# 🎓 Analisis Nilai Mahasiswa Praktikum — ML Deployment

Dashboard interaktif berbasis **Streamlit** untuk menganalisis pola nilai mahasiswa menggunakan 2 model Machine Learning: **KMeans Clustering** dan **Random Forest Regressor** (yang juga difungsikan untuk deteksi anomali).

---

## 📁 Struktur Proyek

```
deployment-streamlit-mahasiswa/
│
├── app.py                  # Aplikasi Streamlit utama (UI & Inference)
├── train_models.py         # Script training model (jalankan sekali)
├── requirements.txt        # Daftar dependencies Python
│
├── .streamlit/
│   └── config.toml         # Konfigurasi tema Streamlit (Brutalist style)
│
└── models/                 # Folder hasil training (auto-generated)
    ├── kmeans_model.joblib       # Model KMeans tersimpan
    ├── scaler_kmeans.joblib      # StandardScaler untuk KMeans
    ├── kmeans_info.json          # Statistik tiap cluster (rata-rata TP & TMD)
    ├── regression_model.joblib   # Model Random Forest tersimpan
    └── regression_info.json      # Metrics, feature importances, residual stats
```

---

## 🚀 Cara Menjalankan

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Training Model (hanya perlu dilakukan sekali / saat data berubah)
```bash
python3 train_models.py
```
Script ini akan:
- Mengunduh dataset dari Google Drive secara otomatis
- Melatih 2 model (KMeans + Random Forest)
- Menyimpan semua model dan metadata ke folder `models/`

### 3. Jalankan Aplikasi Streamlit
```bash
python3 -m streamlit run app.py
```
Akses di browser: `http://localhost:8501`

---

## 📄 Penjelasan File

### `train_models.py`
Script training pipeline yang berjalan **sekali offline**. Tugasnya adalah:
- Mengunduh 2 dataset (nilai TP dan nilai TMD) dari Google Drive
- Melatih model KMeans untuk segmentasi mahasiswa
- Melatih Random Forest untuk prediksi TMD sekaligus menghitung statistik populasi
- Menyimpan semua artifact ke folder `models/`

> **Catatan:** Script ini mengandung workaround SSL untuk macOS (`certifi`) agar download dari Google Drive berhasil.

---

### `app.py`
Aplikasi Streamlit yang melayani **3 halaman analisis**:

| Halaman | Fungsi |
|---------|--------|
| 🏠 Home | Ringkasan proyek dan statistik dataset |
| 📊 Clustering | Input nilai TP → Prediksi cluster mahasiswa |
| 📈 Prediksi TMD | Input nilai TP → Prediksi nilai ujian akhir |
| 🔍 Deteksi Anomali | Input TP + TMD → Deteksi ketidakwajaran nilai |

Model di-load sekali menggunakan `@st.cache_resource` agar tidak di-reload setiap interaksi user.

---

### `requirements.txt`
Dependencies yang dibutuhkan:
```
streamlit>=1.30.0        # Framework UI
scikit-learn>=1.3.0      # Model ML
pandas>=2.0.0            # Pengolahan data
numpy>=1.24.0            # Komputasi numerik
matplotlib>=3.7.0        # Visualisasi
seaborn>=0.12.0          # Visualisasi (heatmap dsb)
joblib>=1.3.0            # Serialisasi model
```

---

### `.streamlit/config.toml`
Konfigurasi tema visual Streamlit menggunakan gaya **Neo-Brutalism**:
- Background cream (`#F5F0E8`)
- Teks hitam pekat
- Aksen merah (`#FF3333`) dan kuning (`#FFE500`)
- Font monospace (`Space Mono`)

---

## 🤖 Detail Model

### Model 1: KMeans Clustering
**Tujuan:** Mengelompokkan mahasiswa ke dalam profil/cluster berdasarkan performa keseluruhan (TP1–TP9 + ujian TMD).

| Parameter | Nilai |
|-----------|-------|
| Algoritma | `KMeans` (scikit-learn) |
| Jumlah Cluster | k=2 (dipilih otomatis via Silhouette Score) |
| Preprocessing | `StandardScaler` (z-score normalisasi) |
| Fitur Input | TP1–TP9 + TMD |
| Silhouette Score | 0.2963 |

**Cara pemilihan k optimal:**
Script mencoba nilai k dari 2 sampai 10, lalu memilih k dengan **Silhouette Score tertinggi**. Silhouette Score mengukur seberapa kohesif suatu cluster dan seberapa terpisah dari cluster lain (rentang: -1 s.d. 1, semakin tinggi semakin baik).

**Hasil Cluster:**
| Cluster | Jumlah | Avg TP | Avg TMD | Profil |
|---------|--------|--------|---------|--------|
| 0 | 28 mhs | 75.7 | 110.1 | 🌟 High Performer |
| 1 | 40 mhs | 27.1 | 50.5 | ⚠️ Perlu Perhatian |

**Artifact tersimpan:**
- `kmeans_model.joblib` — model untuk prediksi cluster mahasiswa baru
- `scaler_kmeans.joblib` — scaler untuk normalisasi input sebelum prediksi
- `kmeans_info.json` — rata-rata nilai TP & TMD per cluster (untuk penjelasan otomatis di UI)

---

### Model 2: Random Forest Regressor
**Tujuan:** Memprediksi nilai ujian akhir (TMD) berdasarkan nilai tugas mingguan (TP1–TP9). Model ini juga digunakan sebagai basis **Deteksi Anomali**.

| Parameter | Nilai |
|-----------|-------|
| Algoritma | `RandomForestRegressor` (scikit-learn) |
| n_estimators | 100 pohon |
| max_depth | 5 (dibatasi agar tidak overfit) |
| random_state | 42 (reproducibility) |
| Fitur Input | TP1–TP9 (9 fitur) |
| Target Output | TMD (nilai ujian, skala 0–100+) |
| Data Training | 68 mahasiswa (setelah merge, di-split 54 Train / 14 Test) |
| **R² Score** | **0.80 (Test Set)** |
| **MSE** | **553.39 (Test Set)** |

> **Mengapa Random Forest, bukan Linear Regression?**
> Linear Regression menghasilkan R² yang sangat rendah pada dataset ini karena hubungannya sangat non-linear. Random Forest mampu menangkap pola **non-linear** antar nilai TP, sehingga R² mencapai 0.80 pada data Testing. `max_depth=5` sengaja dibatasi untuk mencegah overfitting.

**Artifact tersimpan:**
- `regression_model.joblib` — model untuk prediksi TMD dan residual anomali
- `regression_info.json` — berisi:
  - `r2_score`, `mse` → metrik evaluasi
  - `feature_importances` → kontribusi tiap TP dalam memprediksi TMD
  - `residual_std`, `residual_mean` → statistik error model (dipakai sebagai threshold anomali)
  - `feature_stats` → mean & std tiap fitur (TP1–TP9, TMD) dari data training (dipakai untuk Z-Score)

---

### Fitur Deteksi Anomali (berbasis Random Forest Residual)
**Tujuan:** Mendeteksi ketidakwajaran nilai mahasiswa, khususnya ketidaksesuaian antara performa tugas harian (TP) dan nilai ujian akhir (TMD).

**Ini bukan model tersendiri**, melainkan analisis lanjutan dari Random Forest Regressor.

**Cara Kerja:**
```
1. Input: Nilai TP1–TP9 + TMD asli dari mahasiswa
2. Random Forest memprediksi: TMD_prediksi = RF.predict(TP1–TP9)
3. Hitung selisih: residual = |TMD_asli - TMD_prediksi|
4. Bandingkan dengan threshold: threshold = 2 × residual_std (≈ 25.4 poin)
5. Jika residual > threshold → ANOMALI
```

**Interpretasi Anomali:**

| Kondisi | Indikasi |
|---------|----------|
| TMD asli << TMD prediksi (TP bagus, TMD jeblok) | 🚨 Joki Tugas / Plagiasi |
| TMD asli >> TMD prediksi (TP jelek, TMD sangat tinggi) | 🚨 Kecurangan Ujian |

**Mengapa threshold = 2 × residual_std?**
Dalam statistik, nilai yang menyimpang lebih dari 2 standar deviasi dari rata-rata dianggap signifikan (hanya ~5% data yang wajar melewati batas ini). `residual_std` dihitung dari error model di data training, sehingga threshold-nya **berbasis data nyata**, bukan nilai sembarang.

---

## 📊 Arsitektur Sistem

```
Dataset Google Drive
        │
        ▼
  train_models.py
  ┌─────────────────────────────────┐
  │  1. Download data (TP + TMD)    │
  │  2. KMeans Clustering           │ ──► kmeans_model.joblib
  │  3. Random Forest Regressor     │ ──► regression_model.joblib
  │     └─ Hitung residual_std      │ ──► regression_info.json
  └─────────────────────────────────┘
        │
        ▼ (models/ folder)
      app.py
  ┌─────────────────────────────────┐
  │  Load models (@cache_resource)  │
  │  ┌──────────────────────────┐   │
  │  │ 📊 Clustering Page        │   │
  │  │ 📈 Regresi Page           │   │
  │  │ 🔍 Anomali Page           │   │
  │  └──────────────────────────┘   │
  └─────────────────────────────────┘
        │
        ▼
  Streamlit UI (localhost:8501)
```

---

## 📝 Catatan Teknis

- **Reproducibility:** Semua model menggunakan `random_state=42` agar hasil training konsisten setiap kali dijalankan ulang.
- **SSL Fix:** Script training menggunakan `certifi` untuk mengatasi masalah SSL certificate di macOS saat mengunduh dari Google Drive.
- **Cache:** Streamlit men-cache model menggunakan `@st.cache_resource` sehingga model hanya di-load sekali saat pertama kali diakses, bukan setiap kali user berinteraksi.
- **Data Merge:** Dataset TP dan TMD yang baru masing-masing berisi 68 mahasiswa dan di-merge dengan sempurna menghasilkan 68 data lengkap untuk ditraining.
- **Notebook Eksperimen:** File notebook seperti `modalmodelmodol.ipynb` adalah file coretan eksperimen lama. File tersebut *sudah tidak diperlukan lagi* untuk menjalankan aplikasi ini secara *production*. Seluruh logika telah diintegrasikan secara rapi ke `train_models.py` dan `app.py`.
