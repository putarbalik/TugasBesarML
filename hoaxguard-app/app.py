import re
import string
import math
import joblib
import streamlit as st

# Konfigurasi halaman
st.set_page_config(
    page_title="HoaxGuard - Deteksi Berita Hoax",
    page_icon="🛡️",
    layout="centered"
)

# Load bundel model & TF-IDF (.pth)
@st.cache_resource
def load_model():
    bundle = joblib.load("hoaxguard_model.pth")
    return bundle["model"], bundle["tfidf"]

model, tfidf = load_model()

# Preprocessing identik dengan Google Colab (Part 2)
def clean_text(text):
    text = re.sub(r'^.*?\(Reuters\)\s*-\s*', '', text)
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), ' ', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Antarmuka Pengguna (UI)
st.title("🛡️ HoaxGuard")
st.subheader("Sistem Deteksi Otomatis Berita Hoax (CRISP-DM)")
st.caption("Faisal Adam (202343501465) — Kelas R7R | Model: Passive Aggressive + TF-IDF")
st.divider()

title_input = st.text_input(
    "Judul Berita (Bahasa Inggris):",
    placeholder="Contoh: Breaking news about global internet shutdown..."
)

body_input = st.text_area(
    "Isi Artikel Berita (Bahasa Inggris):",
    height=180,
    placeholder="Tempel isi teks berita di sini..."
)

if st.button("Periksa Berita", type="primary", use_container_width=True):
    combined_text = f"{title_input} {body_input}".strip()
    
    if not combined_text:
        st.warning("Silakan masukkan judul atau isi berita terlebih dahulu.")
    else:
        cleaned = clean_text(combined_text)
        vectorized = tfidf.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        
        # Hitung skor keyakinan dari margin decision_function (sigmoid)
        margin = abs(model.decision_function(vectorized)[0])
        confidence = (1 / (1 + math.exp(-margin))) * 100

        st.divider()
        if prediction == 1:
            st.error(f"### 🚨 TERINDIKASI HOAX\nTingkat Keyakinan: **{confidence:.2f}%**\n\nRekomendasi: Tahan publikasi dan lakukan verifikasi manual.")
        else:
            st.success(f"### ✅ TERINDIKASI FAKTA\nTingkat Keyakinan: **{confidence:.2f}%**\n\nBerita konsisten dengan pola artikel faktual pada data latih.")