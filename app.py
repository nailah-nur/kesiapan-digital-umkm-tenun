import json
from pathlib import Path

import pandas as pd
import streamlit as st
from xgboost import XGBClassifier

st.set_page_config(
    page_title="Klasifikasi Kesiapan Digital UMKM Tenun Sultra",
    page_icon="🧶",
    layout="wide"
)

@st.cache_resource
def load_artifacts():
    base_dir = Path(__file__).resolve().parent
    model = XGBClassifier()
    model.load_model(str(base_dir / "model_xgboost_native.json"))
    with open(base_dir / "metadata_model.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata

try:
    model_ml, metadata = load_artifacts()
    FITUR = metadata["fitur"]
    NAMA_MODEL = metadata.get("model_terpilih_berdasarkan_cv_f1_macro", "XGBoost")
except Exception as e:
    st.error(f"Gagal memuat file model: {e}")
    st.stop()

BASIS_ATURAN = [
    {
        "kode": "R1",
        "klaster": "K1: Literasi Digital Dasar & Kehadiran Daring",
        "deskripsi": "Status Rintisan (0) AND Belum menggunakan internet (Internet_Usage = 0)",
        "rekomendasi": "Pelatihan literasi digital dasar, penggunaan smartphone, & pembuatan akun WhatsApp Business/Facebook",
        "cf_rule": 0.90,
        "kondisi": lambda f, ml: ml == 0 and f["Internet_Usage"] == 0,
        "cf_fakta_fn": lambda f: 1.0
    },
    {
        "kode": "R2",
        "klaster": "K1: Literasi Digital Dasar & Kehadiran Daring",
        "deskripsi": "Status Rintisan (0) AND Pemasaran masih pasif (Marketing_Effort <= 2)",
        "rekomendasi": "Workshop fotografi produk kain tenun menggunakan ponsel & pembuatan katalog digital sederhana",
        "cf_rule": 0.80,
        "kondisi": lambda f, ml: ml == 0 and f["Marketing_Effort"] <= 2,
        "cf_fakta_fn": lambda f: round(1.0 - ((f["Marketing_Effort"] - 1) / 6.0) * 0.4, 2)
    },
    {
        "kode": "R3",
        "klaster": "K1: Literasi Digital Dasar & Kehadiran Daring",
        "deskripsi": "Status Rintisan (0) AND Sudah pakai internet (Internet_Usage = 1) namun penjualan stagnan",
        "rekomendasi": "Pendampingan konversi akun media sosial pribadi menjadi saluran jualan & teknik promosi terarah",
        "cf_rule": 0.85,
        "kondisi": lambda f, ml: ml == 0 and f["Internet_Usage"] == 1,
        "cf_fakta_fn": lambda f: 1.0
    },
    {
        "kode": "R4",
        "klaster": "K2: Tata Kelola Keuangan & Akses Permodalan",
        "deskripsi": "Status Rintisan (0) AND Belum melakukan pencatatan keuangan (Financial_Record_Keeping = 0)",
        "rekomendasi": "Pendampingan pembukuan arus kas sederhana & pemisahan keuangan usaha dari rumah tangga",
        "cf_rule": 0.85,
        "kondisi": lambda f, ml: ml == 0 and f["Financial_Record_Keeping"] == 0,
        "cf_fakta_fn": lambda f: 1.0
    },
    {
        "kode": "R5",
        "klaster": "K2: Tata Kelola Keuangan & Akses Permodalan",
        "deskripsi": "Status Rintisan (0) AND Modal terbatas (Initial_Capital = 0) AND Belum bermitra (Partnership = 0)",
        "rekomendasi": "Fasilitasi akses pembiayaan mikro (KUR) & penguatan kelembagaan kelompok/koperasi tenun",
        "cf_rule": 0.80,
        "kondisi": lambda f, ml: ml == 0 and f["Initial_Capital"] == 0 and f["Partnership"] == 0,
        "cf_fakta_fn": lambda f: 1.0
    },
    {
        "kode": "R6",
        "klaster": "K2: Tata Kelola Keuangan & Akses Permodalan",
        "deskripsi": "Status Siap Digital (1) AND Belum melakukan pencatatan keuangan (Financial_Record_Keeping = 0)",
        "rekomendasi": "Digitalisasi pencatatan keuangan (aplikasi akuntansi UMKM) & perhitungan HPP kain tenun",
        "cf_rule": 0.90,
        "kondisi": lambda f, ml: ml == 1 and f["Financial_Record_Keeping"] == 0,
        "cf_fakta_fn": lambda f: 1.0
    },
    {
        "kode": "R7",
        "klaster": "K3: Legalitas Usaha & Inkubasi Inovasi Produk",
        "deskripsi": "Status Siap Digital (1) AND Belum memiliki rencana/legalitas usaha (Business_Plan = 0)",
        "rekomendasi": "Pendampingan penerbitan Nomor Induk Berusaha (NIB/OSS) & perlindungan HKI motif tenun khas",
        "cf_rule": 0.90,
        "kondisi": lambda f, ml: ml == 1 and f["Business_Plan"] == 0,
        "cf_fakta_fn": lambda f: 1.0
    },
    {
        "kode": "R8",
        "klaster": "K3: Legalitas Usaha & Inkubasi Inovasi Produk",
        "deskripsi": "Pengalaman usaha >= 8 tahun (Industry_Experience >= 8) AND Minim pendampingan (Professional_Advice <= 2)",
        "rekomendasi": "Inkubasi diversifikasi desain tenun modern & manajemen rantai pasok bahan baku benang",
        "cf_rule": 0.75,
        "kondisi": lambda f, ml: f["Industry_Experience"] >= 8 and f["Professional_Advice"] <= 2,
        "cf_fakta_fn": lambda f: round(1.0 - ((f["Professional_Advice"] - 1) / 6.0) * 0.4, 2)
    },
    {
        "kode": "R9",
        "klaster": "K4: Akselerasi Marketplace & Kemitraan Pasar",
        "deskripsi": "Status Siap Digital (1) AND Sudah pakai internet (Internet_Usage = 1) AND Pemasaran aktif (Marketing_Effort >= 4)",
        "rekomendasi": "Akselerasi onboarding ke marketplace nasional (Shopee/Tokopedia) & pelatihan live commerce",
        "cf_rule": 0.90,
        "kondisi": lambda f, ml: ml == 1 and f["Internet_Usage"] == 1 and f["Marketing_Effort"] >= 4,
        "cf_fakta_fn": lambda f: round(0.6 + ((f["Marketing_Effort"] - 1) / 6.0) * 0.4, 2)
    },
    {
        "kode": "R10",
        "klaster": "K4: Akselerasi Marketplace & Kemitraan Pasar",
        "deskripsi": "Status Siap Digital (1) AND Belum menjalin kemitraan (Partnership = 0)",
        "rekomendasi": "Business matching dengan galeri Dekranasda, desainer busana, & gerai oleh-oleh Sultra",
        "cf_rule": 0.85,
        "kondisi": lambda f, ml: ml == 1 and f["Partnership"] == 0,
        "cf_fakta_fn": lambda f: 1.0
    }
]

def combine_cf(cf_list):
    cf_total = cf_list[0]
    for cf in cf_list[1:]:
        cf_total = cf_total + cf * (1.0 - cf_total)
    return cf_total

def kategori_kebutuhan(cf_tertinggi):
    if cf_tertinggi >= 0.85:
        return "Sangat Tinggi (Prioritas Utama)"
    elif cf_tertinggi >= 0.70:
        return "Tinggi (Perlu Intervensi Terjadwal)"
    else:
        return "Sedang (Pendampingan Berkala)"

def jalankan_forward_chaining_cf(fakta_responden, prediksi_ml):
    jejak_aturan = []
    klaster_cf = {}
    klaster_aksi = {}

    for rule in BASIS_ATURAN:
        if rule["kondisi"](fakta_responden, prediksi_ml):
            cf_fakta = rule["cf_fakta_fn"](fakta_responden)
            cf_hasil = round(rule["cf_rule"] * cf_fakta, 4)

            klaster = rule["klaster"]
            klaster_cf.setdefault(klaster, []).append(cf_hasil)
            klaster_aksi.setdefault(klaster, []).append(f"[{rule['kode']}] {rule['rekomendasi']}")

            jejak_aturan.append({
                "Kode": rule["kode"],
                "Aturan IF-THEN Terpenuhi": rule["deskripsi"],
                "Klaster Pendampingan": klaster,
                "CF Aturan": rule["cf_rule"],
                "CF Fakta": cf_fakta,
                "CF Hasil": cf_hasil
            })

    if not jejak_aturan:
        klaster_default = "K0: Pemeliharaan Kapasitas & Evaluasi Berkala"
        klaster_cf[klaster_default] = [0.65]
        klaster_aksi[klaster_default] = ["[R-Default] Monitoring berkala stabilitas produksi dan pemasaran"]
        jejak_aturan.append({
            "Kode": "R-Default",
            "Aturan IF-THEN Terpenuhi": "Tidak ada hambatan kritis pada R1-R10",
            "Klaster Pendampingan": klaster_default,
            "CF Aturan": 0.65,
            "CF Fakta": 1.0,
            "CF Hasil": 0.65
        })

    ringkasan_klaster = []
    for klaster, daftar_cf in klaster_cf.items():
        cf_gabungan = combine_cf(daftar_cf)
        ringkasan_klaster.append({
            "Prioritas Klaster Strategi": klaster,
            "Aturan Aktif": len(daftar_cf),
            "CF Kombinasi": round(cf_gabungan, 4),
            "Keyakinan (%)": f"{cf_gabungan * 100:.2f}%",
            "Rekomendasi Pendampingan": " | ".join(klaster_aksi[klaster])
        })

    df_jejak = pd.DataFrame(jejak_aturan)
    df_hasil_cf = pd.DataFrame(ringkasan_klaster).sort_values(
        by="CF Kombinasi", ascending=False
    ).reset_index(drop=True)

    cf_max = df_hasil_cf.iloc[0]["CF Kombinasi"]
    return {
        "tingkat_kebutuhan": kategori_kebutuhan(cf_max),
        "cf_tertinggi": cf_max,
        "jejak_aturan": df_jejak,
        "rekomendasi_klaster": df_hasil_cf
    }

st.title("🧶 Sistem Klasifikasi Kesiapan Digital & Strategi Pendampingan UMKM Tenun")
st.markdown(
    f"**Studi Kasus:** UMKM Perempuan Perajin Tenun Sulawesi Tenggara | "
    f"**Model ML:** `{NAMA_MODEL}` | **AI Klasik:** `Forward Chaining + Certainty Factor`"
)
st.divider()

with st.sidebar:
    st.header("ℹ️ Arsitektur Sistem")
    st.info(
        "**1. Tahap Klasifikasi (ML):**\n"
        f"Menggunakan pipeline **{NAMA_MODEL}** untuk memetakan profil 10 indikator usaha ke dalam "
        "*Tahap Rintisan (0)* atau *Siap Digitalisasi (1)*.\n\n"
        "**2. Tahap Inferensi (AI Klasik):**\n"
        "Menggunakan **Forward Chaining (10 Aturan IF–THEN)** dan **Certainty Factor** secara terpisah "
        "dari probabilitas ML untuk menentukan prioritas pendampingan."
    )
    st.caption("Tugas Proyek Final Kecerdasan Buatan — Teknik Informatika UHO")

st.subheader("📋 Input Profil & Indikator Usaha Tenun")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("1. Usia Pelaku Usaha (Tahun)", min_value=18, max_value=85, value=42, step=1)

    edu_options = {
        "SD / Sederajat": 1,
        "SMP / Sederajat": 2,
        "SMA / SMK / Sederajat": 3,
        "Diploma (D1/D2/D3)": 4,
        "Sarjana (S1) ke atas": 5
    }
    edu_label = st.selectbox("2. Jenjang Pendidikan Terakhir", list(edu_options.keys()), index=2)
    education = edu_options[edu_label]

    cap_options = {
        "Modal Terbatas (Di bawah Rp 5.000.000)": 0,
        "Modal Memadai (Rp 5.000.000 ke atas)": 1
    }
    cap_label = st.radio("3. Kecukupan Modal Awal", list(cap_options.keys()), index=0)
    initial_capital = cap_options[cap_label]

    fin_options = {
        "Tidak melakukan pencatatan keuangan": 0,
        "Ya, melakukan pencatatan keuangan rutin": 1
    }
    fin_label = st.radio("4. Pencatatan Keuangan Usaha", list(fin_options.keys()), index=0)
    financial_record = fin_options[fin_label]

    net_options = {
        "Tidak menggunakan internet untuk usaha": 0,
        "Ya, menggunakan internet/media sosial untuk usaha": 1
    }
    net_label = st.radio("5. Penggunaan Internet / Media Sosial", list(net_options.keys()), index=1)
    internet_usage = net_options[net_label]

with col2:
    plan_options = {
        "Belum memiliki rencana usaha / NIB": 0,
        "Sudah memiliki rencana usaha / legalitas (NIB)": 1
    }
    plan_label = st.radio("6. Rencana Usaha / Legalitas Resmi (NIB)", list(plan_options.keys()), index=0)
    business_plan = plan_options[plan_label]

    part_options = {
        "Belum bermitra (Berjalan sendiri)": 0,
        "Sudah menjalin kemitraan (Galeri/Koperasi/Instansi)": 1
    }
    part_label = st.radio("7. Kemitraan Usaha", list(part_options.keys()), index=0)
    partnership = part_options[part_label]

    industry_exp = st.number_input(
        "8. Lama Menekuni Usaha Tenun (Tahun)",
        min_value=0,
        max_value=60,
        value=12,
        step=1
    )
    marketing_effort = st.slider(
        "9. Keaktifan Upaya Pemasaran (Skala 1 = Sangat Pasif, 7 = Sangat Aktif)",
        min_value=1,
        max_value=7,
        value=4
    )
    professional_advice = st.slider(
        "10. Frekuensi Pendampingan / Pelatihan UMKM (Skala 1 = Tidak Pernah, 7 = Sangat Sering)",
        min_value=1,
        max_value=7,
        value=3
    )

st.divider()
if st.button("🔍 Analisis Kesiapan Digital & Rekomendasi Pendampingan", type="primary", width="stretch"):
    fakta_input = {
        "Age": int(age),
        "Education": int(education),
        "Initial_Capital": int(initial_capital),
        "Financial_Record_Keeping": int(financial_record),
        "Internet_Usage": int(internet_usage),
        "Business_Plan": int(business_plan),
        "Marketing_Effort": int(marketing_effort),
        "Partnership": int(partnership),
        "Industry_Experience": int(industry_exp),
        "Professional_Advice": int(professional_advice)
    }
    df_input = pd.DataFrame([fakta_input])[FITUR]
    pred_kelas = int(model_ml.predict(df_input)[0])
    status_teks = "Siap Digitalisasi (1)" if pred_kelas == 1 else "Tahap Rintisan (0)"
    hasil_cf = jalankan_forward_chaining_cf(fakta_input, pred_kelas)

    st.subheader("📊 Hasil Evaluasi Sistem Terintegrasi")
    m1, m2, m3 = st.columns(3)
    m1.metric("Klasifikasi Kesiapan (ML)", status_teks)
    m2.metric("Tingkat Kebutuhan Pendampingan", hasil_cf["tingkat_kebutuhan"])
    m3.metric("Keyakinan Rekomendasi Tertinggi (CF)", f"{hasil_cf['cf_tertinggi'] * 100:.2f}%")

    if pred_kelas == 1:
        st.success(
            "Interpretasi Status: Usaha tenun ini memiliki fondasi kesiapan untuk melakukan "
            "akselerasi digital dan perluasan saluran pemasaran daring."
        )
    else:
        st.warning(
            "Interpretasi Status: Usaha tenun ini masih berada pada tahap rintisan dan memerlukan "
            "penguatan fondasi literasi digital dasar, tata kelola keuangan, atau permodalan."
        )

    st.subheader("🎯 Prioritas Strategi Pendampingan (Certainty Factor)")
    st.dataframe(hasil_cf["rekomendasi_klaster"], width="stretch", hide_index=True)
    with st.expander("🔎 Lihat Jejak Penalaran Aturan (Forward Chaining Trace)", expanded=True):
        st.dataframe(hasil_cf["jejak_aturan"], width="stretch", hide_index=True)