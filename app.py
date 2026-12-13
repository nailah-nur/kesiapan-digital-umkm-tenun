import html
import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from xgboost import XGBClassifier

st.set_page_config(
    page_title="Kesiapan Digital UMKM Tenun Sultra",
    page_icon="🧶",
    layout="wide",
)

# ============================================================
# TEMA VISUAL: motif tenun (zig-zag & belah ketupat)
# Palet: indigo celup, merah marun, emas benang, krem kapas
# ============================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,800&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root{
  --indigo:#1B1F4B; --indigo2:#2B3070; --marun:#9E1B32; --emas:#D9A93B;
  --emas-muda:#F3DFA2; --kapas:#F6F2EA; --kartu:#FFFFFF; --tinta:#1D1A2F; --abu:#6B6880;
}
html, body, [class*="css"], .stApp { font-family:'Plus Jakarta Sans',sans-serif; color:var(--tinta); }
.stApp { background:var(--kapas); }
header[data-testid="stHeader"]{ background:transparent; }
.block-container{ padding-top:1.2rem; max-width:1200px; }
#MainMenu, footer{ visibility:hidden; }

/* ---------- pita tenun ---------- */
.pita{
  height:16px; width:100%;
  background:
    linear-gradient(135deg, var(--emas) 25%, transparent 25%) -8px 0/16px 16px,
    linear-gradient(225deg, var(--emas) 25%, transparent 25%) -8px 0/16px 16px,
    linear-gradient(315deg, var(--emas) 25%, transparent 25%) 0 0/16px 16px,
    linear-gradient(45deg,  var(--emas) 25%, transparent 25%) 0 0/16px 16px,
    var(--marun);
}
.pita.tipis{ height:10px; background-size:10px 10px; }

/* ---------- hero ---------- */
.hero{
  position:relative; overflow:hidden; border-radius:18px; margin-bottom:1.6rem;
  background:
    repeating-linear-gradient(45deg, rgba(217,169,59,.07) 0 2px, transparent 2px 26px),
    repeating-linear-gradient(-45deg, rgba(217,169,59,.07) 0 2px, transparent 2px 26px),
    linear-gradient(120deg, var(--indigo) 0%, var(--indigo2) 100%);
  box-shadow:0 14px 34px rgba(27,31,75,.28);
}
.hero-isi{ padding:2.1rem 2.4rem 1.7rem; }
.hero h1{
  font-family:'Fraunces',serif; font-weight:800; font-size:2.35rem; line-height:1.15;
  color:#fff; margin:0 0 .6rem; letter-spacing:-.01em;
}
.hero p{ color:#D9DBF5; font-size:1.02rem; max-width:760px; margin:0 0 1.1rem; line-height:1.6; }
.chip{
  display:inline-block; padding:.32rem .8rem; margin:0 .45rem .4rem 0; border-radius:999px;
  font-size:.82rem; font-weight:600; color:var(--indigo); background:var(--emas-muda);
}
.chip.gelap{ background:rgba(255,255,255,.12); color:#fff; border:1px solid rgba(255,255,255,.25); }

/* ---------- judul seksi ---------- */
.judul-seksi{
  font-family:'Fraunces',serif; font-weight:800; font-size:1.55rem; color:var(--indigo);
  margin:1.6rem 0 .3rem; display:flex; align-items:center; gap:.7rem;
}
.judul-seksi::before{
  content:""; width:14px; height:14px; background:var(--marun); transform:rotate(45deg);
  box-shadow:0 0 0 3px var(--emas);
}
.sub-seksi{ color:var(--abu); margin:0 0 1rem; font-size:.95rem; }

/* ---------- kartu input ---------- */
div[data-testid="stVerticalBlockBorderWrapper"]{
  background:var(--kartu); border:1px solid #E6DFD0 !important; border-radius:14px !important;
  box-shadow:0 4px 14px rgba(27,31,75,.06); border-top:5px solid var(--marun) !important;
}
.kartu-judul{ font-weight:700; color:var(--indigo); font-size:1.05rem; margin-bottom:.4rem; }

/* ---------- tombol ---------- */
.stButton > button[kind="primary"]{
  background:linear-gradient(90deg,var(--marun),#C0392B); border:none; color:#fff;
  font-weight:700; font-size:1.05rem; padding:.85rem 1rem; border-radius:12px;
  box-shadow:0 8px 20px rgba(158,27,50,.35); transition:transform .15s, box-shadow .15s;
}
.stButton > button[kind="primary"]:hover{ transform:translateY(-2px); box-shadow:0 12px 26px rgba(158,27,50,.45); }

/* ---------- kartu ringkasan hasil ---------- */
.grid3{ display:grid; grid-template-columns:repeat(3,1fr); gap:1rem; margin:.4rem 0 1.1rem; }
@media(max-width:900px){ .grid3{ grid-template-columns:1fr; } }
.ringkas{
  background:var(--kartu); border-radius:16px; padding:1.3rem 1.4rem; border:1px solid #E6DFD0;
  box-shadow:0 6px 18px rgba(27,31,75,.08); position:relative; overflow:hidden; min-height:170px;
}
.ringkas .label{ color:var(--abu); font-size:.88rem; font-weight:600; margin-bottom:.7rem; }
.ringkas .nilai{ font-family:'Fraunces',serif; font-weight:800; font-size:1.65rem; line-height:1.25; color:var(--indigo); }
.ringkas .ket{ color:var(--abu); font-size:.88rem; margin-top:.6rem; line-height:1.5; }
.ringkas.rintisan{ border-left:8px solid var(--marun); }
.ringkas.siap{ border-left:8px solid #1E8E5A; }
.ringkas.siap .nilai{ color:#146C43; }
.ringkas.rintisan .nilai{ color:var(--marun); }
.lencana{
  display:inline-block; padding:.35rem .85rem; border-radius:999px; font-weight:700; font-size:.92rem; color:#fff;
}
.lv-sangat{ background:var(--marun); } .lv-tinggi{ background:#D9822B; } .lv-sedang{ background:#2A8C9A; }

/* cincin keyakinan */
.cincin-wrap{ display:flex; align-items:center; gap:1.1rem; }
.cincin{
  --p:0; width:104px; height:104px; border-radius:50%; flex:none;
  background:conic-gradient(var(--marun) calc(var(--p)*1%), #EADFCB 0);
  display:flex; align-items:center; justify-content:center;
}
.cincin > div{
  width:78px; height:78px; border-radius:50%; background:#fff; display:flex; align-items:center; justify-content:center;
  font-family:'Fraunces',serif; font-weight:800; font-size:1.2rem; color:var(--indigo);
}

/* ---------- interpretasi ---------- */
.interpretasi{
  border-radius:12px; padding:1rem 1.2rem; line-height:1.6; margin-bottom:.4rem; font-size:.97rem;
}
.interpretasi.rintisan{ background:#FBEBEC; border:1px solid #EFC3C8; color:#5E1420; }
.interpretasi.siap{ background:#E6F4EC; border:1px solid #B7DFC8; color:#14502F; }

/* ---------- kartu klaster rekomendasi ---------- */
.klaster{
  background:var(--kartu); border-radius:16px; border:1px solid #E6DFD0; margin-bottom:1rem;
  box-shadow:0 6px 18px rgba(27,31,75,.07); overflow:hidden;
}
.klaster-kepala{ display:flex; gap:1rem; align-items:center; padding:1.1rem 1.3rem .6rem; flex-wrap:wrap; }
.urutan{
  width:44px; height:44px; flex:none; background:var(--indigo); color:var(--emas-muda);
  display:flex; align-items:center; justify-content:center; font-family:'Fraunces',serif; font-weight:800; font-size:1.2rem;
  transform:rotate(45deg); border-radius:6px; box-shadow:0 0 0 3px var(--emas);
}
.urutan span{ transform:rotate(-45deg); }
.klaster-nama{ font-weight:700; font-size:1.08rem; color:var(--indigo); flex:1; min-width:220px; }
.klaster-skor{ text-align:right; }
.klaster-skor b{ font-family:'Fraunces',serif; font-size:1.6rem; color:var(--marun); }
.klaster-skor small{ display:block; color:var(--abu); font-size:.78rem; }
.bar{ height:9px; background:#EFE7D6; margin:.2rem 1.3rem .9rem; border-radius:99px; overflow:hidden; }
.bar > div{ height:100%; background:linear-gradient(90deg,var(--emas),var(--marun)); border-radius:99px; }
.rek-daftar{ padding:0 1.3rem 1.2rem; }
.rek{ display:flex; gap:.8rem; align-items:flex-start; padding:.65rem 0; border-top:1px dashed #E3D9C3; line-height:1.55; }
.kode{
  flex:none; background:var(--emas-muda); color:var(--indigo); font-weight:700; font-size:.8rem;
  padding:.2rem .55rem; border-radius:6px; margin-top:.1rem;
}

/* ---------- tabel jejak (tidak terpotong) ---------- */
.tabel-bungkus{ overflow-x:auto; border-radius:14px; border:1px solid #E6DFD0; background:#fff; box-shadow:0 4px 14px rgba(27,31,75,.06); }
table.jejak{ width:100%; border-collapse:collapse; font-size:.9rem; }
table.jejak th{
  background:var(--indigo); color:#fff; text-align:left; padding:.75rem .9rem; font-weight:600; white-space:nowrap;
}
table.jejak td{ padding:.75rem .9rem; border-bottom:1px solid #EFE7D6; vertical-align:top; line-height:1.5; word-wrap:break-word; }
table.jejak tr:nth-child(even) td{ background:#FBF8F1; }
table.jejak td.angka{ text-align:center; font-weight:600; white-space:nowrap; }
table.jejak td.hasil{ text-align:center; font-weight:800; color:var(--marun); white-space:nowrap; }
table.jejak td.kd{ font-weight:700; color:var(--indigo); white-space:nowrap; }

/* sidebar */
section[data-testid="stSidebar"]{ background:var(--indigo); }
section[data-testid="stSidebar"] *{ color:#E8E9FA !important; }
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3{ color:var(--emas-muda) !important; font-family:'Fraunces',serif; }
.sb-kotak{ background:rgba(255,255,255,.07); border-radius:12px; padding:.9rem 1rem; margin-bottom:.8rem; font-size:.9rem; line-height:1.55; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def tampil(s: str):
    """Render HTML tanpa indentasi supaya tidak dibaca sebagai blok kode markdown."""
    st.markdown("\n".join(l.strip() for l in s.splitlines() if l.strip()), unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


def persen(x: float) -> str:
    return f"{x * 100:.2f}".replace(".", ",") + "%"


# ============================================================
# MUAT MODEL
# ============================================================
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

# ============================================================
# BASIS ATURAN (logika tidak diubah)
# ============================================================
BASIS_ATURAN = [
    {
        "kode": "R1",
        "klaster": "K1: Literasi Digital Dasar & Kehadiran Daring",
        "deskripsi": "Status Rintisan (0) AND Belum menggunakan internet (Internet_Usage = 0)",
        "rekomendasi": "Pelatihan literasi digital dasar, penggunaan smartphone, & pembuatan akun WhatsApp Business/Facebook",
        "cf_rule": 0.90,
        "kondisi": lambda f, ml: ml == 0 and f["Internet_Usage"] == 0,
        "cf_fakta_fn": lambda f: 1.0,
    },
    {
        "kode": "R2",
        "klaster": "K1: Literasi Digital Dasar & Kehadiran Daring",
        "deskripsi": "Status Rintisan (0) AND Pemasaran masih pasif (Marketing_Effort <= 2)",
        "rekomendasi": "Workshop fotografi produk kain tenun menggunakan ponsel & pembuatan katalog digital sederhana",
        "cf_rule": 0.80,
        "kondisi": lambda f, ml: ml == 0 and f["Marketing_Effort"] <= 2,
        "cf_fakta_fn": lambda f: round(1.0 - ((f["Marketing_Effort"] - 1) / 6.0) * 0.4, 2),
    },
    {
        "kode": "R3",
        "klaster": "K1: Literasi Digital Dasar & Kehadiran Daring",
        "deskripsi": "Status Rintisan (0) AND Sudah pakai internet (Internet_Usage = 1) namun penjualan stagnan",
        "rekomendasi": "Pendampingan konversi akun media sosial pribadi menjadi saluran jualan & teknik promosi terarah",
        "cf_rule": 0.85,
        "kondisi": lambda f, ml: ml == 0 and f["Internet_Usage"] == 1,
        "cf_fakta_fn": lambda f: 1.0,
    },
    {
        "kode": "R4",
        "klaster": "K2: Tata Kelola Keuangan & Akses Permodalan",
        "deskripsi": "Status Rintisan (0) AND Belum melakukan pencatatan keuangan (Financial_Record_Keeping = 0)",
        "rekomendasi": "Pendampingan pembukuan arus kas sederhana & pemisahan keuangan usaha dari rumah tangga",
        "cf_rule": 0.85,
        "kondisi": lambda f, ml: ml == 0 and f["Financial_Record_Keeping"] == 0,
        "cf_fakta_fn": lambda f: 1.0,
    },
    {
        "kode": "R5",
        "klaster": "K2: Tata Kelola Keuangan & Akses Permodalan",
        "deskripsi": "Status Rintisan (0) AND Modal terbatas (Initial_Capital = 0) AND Belum bermitra (Partnership = 0)",
        "rekomendasi": "Fasilitasi akses pembiayaan mikro (KUR) & penguatan kelembagaan kelompok/koperasi tenun",
        "cf_rule": 0.80,
        "kondisi": lambda f, ml: ml == 0 and f["Initial_Capital"] == 0 and f["Partnership"] == 0,
        "cf_fakta_fn": lambda f: 1.0,
    },
    {
        "kode": "R6",
        "klaster": "K2: Tata Kelola Keuangan & Akses Permodalan",
        "deskripsi": "Status Siap Digital (1) AND Belum melakukan pencatatan keuangan (Financial_Record_Keeping = 0)",
        "rekomendasi": "Digitalisasi pencatatan keuangan (aplikasi akuntansi UMKM) & perhitungan HPP kain tenun",
        "cf_rule": 0.90,
        "kondisi": lambda f, ml: ml == 1 and f["Financial_Record_Keeping"] == 0,
        "cf_fakta_fn": lambda f: 1.0,
    },
    {
        "kode": "R7",
        "klaster": "K3: Legalitas Usaha & Inkubasi Inovasi Produk",
        "deskripsi": "Status Siap Digital (1) AND Belum memiliki rencana/legalitas usaha (Business_Plan = 0)",
        "rekomendasi": "Pendampingan penerbitan Nomor Induk Berusaha (NIB/OSS) & perlindungan HKI motif tenun khas",
        "cf_rule": 0.90,
        "kondisi": lambda f, ml: ml == 1 and f["Business_Plan"] == 0,
        "cf_fakta_fn": lambda f: 1.0,
    },
    {
        "kode": "R8",
        "klaster": "K3: Legalitas Usaha & Inkubasi Inovasi Produk",
        "deskripsi": "Pengalaman usaha >= 8 tahun (Industry_Experience >= 8) AND Minim pendampingan (Professional_Advice <= 2)",
        "rekomendasi": "Inkubasi diversifikasi desain tenun modern & manajemen rantai pasok bahan baku benang",
        "cf_rule": 0.75,
        "kondisi": lambda f, ml: f["Industry_Experience"] >= 8 and f["Professional_Advice"] <= 2,
        "cf_fakta_fn": lambda f: round(1.0 - ((f["Professional_Advice"] - 1) / 6.0) * 0.4, 2),
    },
    {
        "kode": "R9",
        "klaster": "K4: Akselerasi Marketplace & Kemitraan Pasar",
        "deskripsi": "Status Siap Digital (1) AND Sudah pakai internet (Internet_Usage = 1) AND Pemasaran aktif (Marketing_Effort >= 4)",
        "rekomendasi": "Akselerasi onboarding ke marketplace nasional (Shopee/Tokopedia) & pelatihan live commerce",
        "cf_rule": 0.90,
        "kondisi": lambda f, ml: ml == 1 and f["Internet_Usage"] == 1 and f["Marketing_Effort"] >= 4,
        "cf_fakta_fn": lambda f: round(0.6 + ((f["Marketing_Effort"] - 1) / 6.0) * 0.4, 2),
    },
    {
        "kode": "R10",
        "klaster": "K4: Akselerasi Marketplace & Kemitraan Pasar",
        "deskripsi": "Status Siap Digital (1) AND Belum menjalin kemitraan (Partnership = 0)",
        "rekomendasi": "Business matching dengan galeri Dekranasda, desainer busana, & gerai oleh-oleh Sultra",
        "cf_rule": 0.85,
        "kondisi": lambda f, ml: ml == 1 and f["Partnership"] == 0,
        "cf_fakta_fn": lambda f: 1.0,
    },
]


def combine_cf(cf_list):
    cf_total = cf_list[0]
    for cf in cf_list[1:]:
        cf_total = cf_total + cf * (1.0 - cf_total)
    return cf_total


def kategori_kebutuhan(cf_tertinggi):
    if cf_tertinggi >= 0.85:
        return "Sangat Tinggi", "lv-sangat", "Prioritas utama, segera dampingi."
    elif cf_tertinggi >= 0.70:
        return "Tinggi", "lv-tinggi", "Perlu intervensi terjadwal."
    else:
        return "Sedang", "lv-sedang", "Pendampingan berkala."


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
            klaster_aksi.setdefault(klaster, []).append((rule["kode"], rule["rekomendasi"]))
            jejak_aturan.append({
                "Kode": rule["kode"],
                "Aturan": rule["deskripsi"],
                "Klaster": klaster,
                "CF Aturan": rule["cf_rule"],
                "CF Fakta": cf_fakta,
                "CF Hasil": cf_hasil,
            })

    if not jejak_aturan:
        klaster_default = "K0: Pemeliharaan Kapasitas & Evaluasi Berkala"
        klaster_cf[klaster_default] = [0.65]
        klaster_aksi[klaster_default] = [("R-Default", "Monitoring berkala stabilitas produksi dan pemasaran")]
        jejak_aturan.append({
            "Kode": "R-Default",
            "Aturan": "Tidak ada hambatan kritis pada R1-R10",
            "Klaster": klaster_default,
            "CF Aturan": 0.65,
            "CF Fakta": 1.0,
            "CF Hasil": 0.65,
        })

    ringkasan = []
    for klaster, daftar_cf in klaster_cf.items():
        ringkasan.append({
            "Klaster": klaster,
            "Aturan Aktif": len(daftar_cf),
            "CF Kombinasi": round(combine_cf(daftar_cf), 4),
            "Aksi": klaster_aksi[klaster],
        })

    df_jejak = pd.DataFrame(jejak_aturan)
    df_klaster = pd.DataFrame(ringkasan).sort_values(by="CF Kombinasi", ascending=False).reset_index(drop=True)
    return {
        "cf_tertinggi": df_klaster.iloc[0]["CF Kombinasi"],
        "jejak_aturan": df_jejak,
        "klaster": df_klaster,
    }


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("## 🧶 Tentang Sistem")
    tampil(f"""
    <div class="sb-kotak"><b>Tahap 1 · Klasifikasi (ML)</b><br>
    Model <b>{esc(NAMA_MODEL)}</b> membaca 10 indikator usaha dan menentukan status:
    Tahap Rintisan (0) atau Siap Digitalisasi (1).</div>
    <div class="sb-kotak"><b>Tahap 2 · Inferensi (AI Klasik)</b><br>
    10 aturan IF–THEN (Forward Chaining) dan Certainty Factor menyusun prioritas pendampingan,
    terpisah dari probabilitas ML.</div>
    """)
    st.markdown("### Cara membaca keyakinan")
    tampil("""
    <div class="sb-kotak">
    <b>≥ 85%</b> Sangat Tinggi, prioritas utama<br>
    <b>70–84%</b> Tinggi, intervensi terjadwal<br>
    <b>&lt; 70%</b> Sedang, pendampingan berkala
    </div>
    """)
    st.caption("Proyek Final Kecerdasan Buatan · Teknik Informatika UHO")

# ============================================================
# HERO
# ============================================================
tampil(f"""
<div class="hero">
  <div class="pita"></div>
  <div class="hero-isi">
    <h1>Kesiapan Digital & Strategi Pendampingan UMKM Tenun Sultra</h1>
    <p>Isi profil usaha tenun, lalu sistem menentukan tahap kesiapan digital dan menyusun
    langkah pendampingan yang paling mendesak.</p>
    <span class="chip">UMKM Perempuan Perajin Tenun</span>
    <span class="chip gelap">Model ML: {esc(NAMA_MODEL)}</span>
    <span class="chip gelap">Forward Chaining + Certainty Factor</span>
  </div>
  <div class="pita tipis"></div>
</div>
""")

# ============================================================
# FORM INPUT
# ============================================================
tampil("""
<div class="judul-seksi">Profil & Indikator Usaha</div>
<div class="sub-seksi">Jawab sesuai kondisi usaha saat ini. Semua pertanyaan perlu diisi.</div>
""")

baris1 = st.columns(2, gap="large")
baris2 = st.columns(2, gap="large")

with baris1[0]:
    with st.container(border=True):
        st.markdown('<div class="kartu-judul">👩 Profil Pelaku Usaha</div>', unsafe_allow_html=True)
        age = st.number_input("Usia pelaku usaha (tahun)", min_value=18, max_value=85, value=42, step=1)
        edu_options = {
            "SD / Sederajat": 1,
            "SMP / Sederajat": 2,
            "SMA / SMK / Sederajat": 3,
            "Diploma (D1/D2/D3)": 4,
            "Sarjana (S1) ke atas": 5,
        }
        edu_label = st.selectbox("Pendidikan terakhir", list(edu_options.keys()), index=2)
        education = edu_options[edu_label]
        industry_exp = st.number_input("Lama menekuni usaha tenun (tahun)", min_value=0, max_value=60, value=12, step=1)

with baris1[1]:
    with st.container(border=True):
        st.markdown('<div class="kartu-judul">💰 Keuangan & Permodalan</div>', unsafe_allow_html=True)
        cap_options = {
            "Modal terbatas (di bawah Rp 5.000.000)": 0,
            "Modal memadai (Rp 5.000.000 ke atas)": 1,
        }
        cap_label = st.radio("Kecukupan modal awal", list(cap_options.keys()), index=0)
        initial_capital = cap_options[cap_label]

        fin_options = {
            "Tidak melakukan pencatatan keuangan": 0,
            "Ya, mencatat keuangan secara rutin": 1,
        }
        fin_label = st.radio("Pencatatan keuangan usaha", list(fin_options.keys()), index=0)
        financial_record = fin_options[fin_label]

with baris2[0]:
    with st.container(border=True):
        st.markdown('<div class="kartu-judul">📱 Digital & Pemasaran</div>', unsafe_allow_html=True)
        net_options = {
            "Tidak memakai internet untuk usaha": 0,
            "Ya, memakai internet/media sosial untuk usaha": 1,
        }
        net_label = st.radio("Penggunaan internet / media sosial", list(net_options.keys()), index=1)
        internet_usage = net_options[net_label]
        marketing_effort = st.slider(
            "Keaktifan pemasaran (1 = sangat pasif, 7 = sangat aktif)", min_value=1, max_value=7, value=4
        )

with baris2[1]:
    with st.container(border=True):
        st.markdown('<div class="kartu-judul">📜 Legalitas, Kemitraan & Pendampingan</div>', unsafe_allow_html=True)
        plan_options = {
            "Belum memiliki rencana usaha / NIB": 0,
            "Sudah memiliki rencana usaha / NIB": 1,
        }
        plan_label = st.radio("Rencana usaha / legalitas (NIB)", list(plan_options.keys()), index=0)
        business_plan = plan_options[plan_label]

        part_options = {
            "Belum bermitra (berjalan sendiri)": 0,
            "Sudah bermitra (galeri/koperasi/instansi)": 1,
        }
        part_label = st.radio("Kemitraan usaha", list(part_options.keys()), index=0)
        partnership = part_options[part_label]

        professional_advice = st.slider(
            "Frekuensi pendampingan/pelatihan (1 = tidak pernah, 7 = sangat sering)", min_value=1, max_value=7, value=3
        )

st.write("")
jalankan = st.button("🔍 Analisis Kesiapan & Rekomendasi Pendampingan", type="primary", width="stretch")

# ============================================================
# HASIL
# ============================================================
if jalankan:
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
        "Professional_Advice": int(professional_advice),
    }
    df_input = pd.DataFrame([fakta_input])[FITUR]
    pred_kelas = int(model_ml.predict(df_input)[0])
    hasil = jalankan_forward_chaining_cf(fakta_input, pred_kelas)

    siap = pred_kelas == 1
    kelas_css = "siap" if siap else "rintisan"
    status_teks = "Siap Digitalisasi" if siap else "Tahap Rintisan"
    status_ket = (
        "Fondasi usaha sudah cukup untuk mempercepat digitalisasi."
        if siap
        else "Usaha perlu memperkuat dasar sebelum melangkah ke digital."
    )
    nama_lv, css_lv, ket_lv = kategori_kebutuhan(hasil["cf_tertinggi"])
    cf_max = float(hasil["cf_tertinggi"])

    tampil('<div class="pita" style="margin-top:1.6rem;border-radius:6px"></div>')
    tampil('<div class="judul-seksi">Hasil Evaluasi</div>')

    tampil(f"""
    <div class="grid3">
      <div class="ringkas {kelas_css}">
        <div class="label">Status kesiapan digital (ML)</div>
        <div class="nilai">{status_teks} ({pred_kelas})</div>
        <div class="ket">{status_ket}</div>
      </div>
      <div class="ringkas">
        <div class="label">Tingkat kebutuhan pendampingan</div>
        <span class="lencana {css_lv}">{nama_lv}</span>
        <div class="ket" style="font-size:.95rem">{ket_lv}</div>
      </div>
      <div class="ringkas">
        <div class="label">Keyakinan rekomendasi tertinggi (CF)</div>
        <div class="cincin-wrap">
          <div class="cincin" style="--p:{cf_max * 100:.2f}"><div>{cf_max * 100:.0f}%</div></div>
          <div class="ket" style="margin:0">Nilai keyakinan gabungan tertinggi dari klaster pendampingan teratas.</div>
        </div>
      </div>
    </div>
    """)

    if siap:
        tampil("""
        <div class="interpretasi siap"><b>Interpretasi:</b> Usaha tenun ini punya fondasi kesiapan untuk
        akselerasi digital dan perluasan saluran pemasaran daring.</div>
        """)
    else:
        tampil("""
        <div class="interpretasi rintisan"><b>Interpretasi:</b> Usaha tenun ini masih di tahap rintisan.
        Perlu penguatan literasi digital dasar, tata kelola keuangan, atau permodalan.</div>
        """)

    # ---------- Prioritas klaster ----------
    tampil("""
    <div class="judul-seksi">Prioritas Pendampingan</div>
    <div class="sub-seksi">Diurutkan dari keyakinan tertinggi. Kerjakan dari atas.</div>
    """)

    for i, row in hasil["klaster"].iterrows():
        item_html = ""
        for kode, teks in row["Aksi"]:
            item_html += f'<div class="rek"><span class="kode">{esc(kode)}</span><span>{esc(teks)}</span></div>'
        cf = float(row["CF Kombinasi"])
        tampil(f"""
        <div class="klaster">
          <div class="klaster-kepala">
            <div class="urutan"><span>{i + 1}</span></div>
            <div class="klaster-nama">{esc(row["Klaster"])}</div>
            <div class="klaster-skor"><b>{persen(cf)}</b><small>{int(row["Aturan Aktif"])} aturan aktif</small></div>
          </div>
          <div class="bar"><div style="width:{cf * 100:.1f}%"></div></div>
          <div class="rek-daftar">{item_html}</div>
        </div>
        """)

    # ---------- Jejak penalaran ----------
    tampil("""
    <div class="judul-seksi">Jejak Penalaran Aturan</div>
    <div class="sub-seksi">Aturan IF–THEN yang terpenuhi oleh data Anda. <b>CF Hasil = CF Aturan × CF Fakta.</b>
    Bila satu klaster memiliki beberapa aturan, nilainya digabung sehingga keyakinan klaster ikut naik.</div>
    """)

    baris_tabel = ""
    for _, r in hasil["jejak_aturan"].iterrows():
        baris_tabel += (
            "<tr>"
            f'<td class="kd">{esc(r["Kode"])}</td>'
            f'<td>{esc(r["Aturan"])}</td>'
            f'<td>{esc(r["Klaster"])}</td>'
            f'<td class="angka">{r["CF Aturan"]:.2f}</td>'
            f'<td class="angka">{r["CF Fakta"]:.2f}</td>'
            f'<td class="hasil">{r["CF Hasil"]:.2f}</td>'
            "</tr>"
        )
    tampil(f"""
    <div class="tabel-bungkus">
    <table class="jejak">
    <thead><tr><th>Kode</th><th>Aturan terpenuhi</th><th>Klaster</th><th>CF Aturan</th><th>CF Fakta</th><th>CF Hasil</th></tr></thead>
    <tbody>{baris_tabel}</tbody>
    </table>
    </div>
    """)

    tampil('<div class="pita tipis" style="margin-top:1.6rem;border-radius:6px"></div>')
