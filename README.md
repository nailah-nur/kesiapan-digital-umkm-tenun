# Klasifikasi Kesiapan Digital UMKM Perempuan Perajin Tenun Sulawesi Tenggara
**Berbasis Random Forest & XGBoost serta Strategi Pendampingan Menggunakan Certainty Factor**

🔗 **Akses Aplikasi Web Interaktif:** [kesiapan-digital-umkm-tenun-nailah.streamlit.app](https://streamlit.app)

## 📌 Ringkasan Proyek
Sistem hibrida yang menggabungkan algoritma *Machine Learning* (**XGBoost** & **Random Forest**) untuk mengklasifikasikan tingkat kesiapan digital UMKM perempuan perajin tenun di Sulawesi Tenggara, serta sistem pakar **Forward Chaining & Certainty Factor (CF)** untuk merekomendasikan klaster prioritas pendampingan (K0–K4).

## 📂 Struktur Repositori
* `Klasifikasi_Tenun_Nailah_Nur_Salsabila_Salim.ipynb`: Notebook Google Colab lengkap (EDA, *preprocessing*, *tuning*, evaluasi model, hingga aturan FC–CF).
* `Data Latih (Kaggle).csv`: Dataset latih publik MSME ($n = 250$, 10 fitur prediktor selaras).
* `Data Uji (Kuisioner).csv`: Dataset uji eksternal teranonimisasi dari 5 sentra tenun Sultra ($n = 50$).
* `app.py`: Kode sumber aplikasi web interaktif berbasis Streamlit.
* `model_terpilih.pkl` & `model_xgboost_native.json`: Model XGBoost terlatih terbaik.
* `basis_aturan_cf.json` & `metadata_model.json`: Basis pengetahuan 10 aturan IF–THEN, bobot CF pakar, dan konfigurasi fitur.
* `requirements.txt`: Daftar pustaka Python untuk *deployment* Streamlit Cloud.

## 📊 Hasil Utama
* **Validasi Silang (5-Fold CV):** XGBoost unggul dengan **F1-Macro 0,9221** (*gap overfitting* 0,0739).
* **Uji Eksternal ($n = 50$):** Akurasi **76,00%** dan **F1-Macro 0,7537**.
* **Distribusi Klaster Prioritas:** **K4 (54,0%)** Akselerasi Marketplace & Kemitraan, **K1 (32,0%)** Literasi Digital Dasar, **K2 (12,0%)** Keuangan & KUR, dan **K0 (2,0%)** Pemeliharaan Kapasitas.

## 🤖 Pernyataan Penggunaan AI

Dalam pengembangan proyek dan penyusunan dokumentasi ini, teknologi *Artificial Intelligence* (AI) generatif dimanfaatkan sebagai asisten pendukung untuk membantu penulisan kode aplikasi web (`app.py`), *debugging*, penataan struktur repositori, serta penyuntingan bahasa. Seluruh perancangan metodologi penelitian, pengumpulan dan validasi data uji lapangan, perumusan basis aturan sistem pakar (*Forward Chaining & Certainty Factor*), serta analisis hasil evaluasi model sepenuhnya dilakukan dan diverifikasi secara mandiri oleh penulis.
---
**Penyusun:** Nailah Nur Salsabila Salim (E1E125023)  Teknik Informatika, Universitas Halu Oleo
