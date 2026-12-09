# 🛡️ HoaxGuard — Sistem Deteksi Otomatis Berita Hoax

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E?logo=scikit-learn&logoColor=white)
![Framework](https://img.shields.io/badge/Framework-CRISP--DM-0D9488)

**HoaxGuard** adalah aplikasi web berbasis Machine Learning untuk mendeteksi dan mengklasifikasikan artikel berita secara otomatis (**Fakta** atau **Terindikasi Hoax**) secara *real-time*. Proyek ini dikembangkan sebagai Tugas Besar mata kuliah Machine Learning dengan pendekatan metodologi **CRISP-DM**.

---

## 👤 Identitas Mahasiswa

| Keterangan | Detail |
| :--- | :--- |
| **Nama** | Faisal Adam |
| **NPM** | 202343501465 |
| **Kelas** | R7R |
| **Notebook Google Colab** | [Buka Notebook Pemodelan (Part 2)](https://colab.research.google.com/drive/1zfT1bCd-0T4WJRJrIipYI7rCxwZTzNPr?usp=sharing) |

---

## 📌 Latar Belakang & Kebutuhan Bisnis

Portal media online, agregator berita, dan tim moderasi konten menerima ribuan artikel setiap hari. Verifikasi fakta secara manual memakan waktu dan tenaga, sementara lolosnya berita palsu (*hoax*) dapat merusak reputasi platform dan menurunkan kepercayaan pembaca.

**HoaxGuard** dirancang sebagai alat bantu penyaringan awal otomatis untuk:
- Mengklasifikasikan judul dan isi artikel berita secara instan.
- Menampilkan status prediksi (**Fakta** / **Terindikasi Hoax**) beserta persentase tingkat keyakinan (*Confidence Score*).
- Meminimalkan *False Negative* (berita hoax yang lolos sebagai fakta) agar tim redaksi dapat memprioritaskan verifikasi manual secara tepat sasaran.

---

## 🔄 Metodologi (CRISP-DM)

1. **Business Understanding:** Menetapkan target utama menekan *False Negative* agar berita hoax tidak lolos publikasi.
2. **Data Understanding:** Eksplorasi dataset berita (`True.csv` & `Fake.csv`), pemeriksaan *missing values*, duplikasi data, dan keseimbangan kelas.
3. **Data Preparation:** Deduplikasi, penghapusan tag `(Reuters) -` untuk mencegah *data leakage*, *text cleaning* (*lowercase*, hapus URL, HTML, tanda baca, dan angka), *Stratified Split* (80% Train : 20% Test), serta ekstraksi fitur menggunakan **TF-IDF Vectorizer** (`stop_words='english'`, `max_df=0.7`, `max_features=10000`).
4. **Modeling:** Melatih dan melakukan *hyperparameter tuning* (`GridSearchCV`, 5-Fold CV) pada tiga algoritma: **Passive Aggressive Classifier**, **Logistic Regression**, dan **Multinomial Naive Bayes**.
5. **Evaluation:** Evaluasi performa menggunakan *Train vs Test Accuracy*, *Precision*, *Recall*, *F1-Score*, dan *Confusion Matrix* untuk memilih model **Goodfit** terbaik.
6. **Deployment:** Mengekspor bundel model terbaik + TF-IDF ke dalam file `hoaxguard_model.pth` dan mengintegrasikannya ke aplikasi web **Streamlit**.

---

## 📊 Dataset

- **Sumber:** [Fake and Real News Dataset (Kaggle — Clément Bisaillon)](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
- **File:** `True.csv` (Label `0` = Fakta) dan `Fake.csv` (Label `1` = Hoax)
- **Fitur Input (`X`):** Gabungan kolom `title` (judul) dan `text` (isi artikel)
- **Jumlah Data Uji (20%):** 7.821 artikel (4.239 Fakta, 3.582 Hoax) setelah deduplikasi.

---

## 🏆 Hasil Evaluasi & Pemilihan Model Goodfit

| Algoritma | Best Hyperparameter | Best CV F1 | Train Acc | Test Acc | Gap (Train–Test) | Precision (Hoax) | Recall (Hoax) | F1-Score (Hoax) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Passive Aggressive** ⭐ | `C=0.1`, `loss='hinge'` | **0.9835** | 0.9981 | **0.9856** | 0.0126 | **0.9857** | **0.9827** | **0.9842** | **Goodfit** |
| **Logistic Regression** | `C=5.0`, `solver='liblinear'` | 0.9816 | 0.9952 | 0.9840 | 0.0112 | 0.9857 | 0.9793 | 0.9825 | Goodfit |
| **Multinomial Naive Bayes** | `alpha=0.1` | 0.9287 | 0.9382 | 0.9288 | 0.0094 | 0.9140 | 0.9322 | 0.9230 | Goodfit |

**Kesimpulan Model Terpilih:**
**Passive Aggressive Classifier (`C=0.1`, `loss='hinge'`)** dipilih sebagai model terbaik karena memperoleh **Test Accuracy tertinggi (98,56%)**, **F1-Score tertinggi (98,42%)**, dan **Recall kelas Hoax tertinggi (98,27%)** dengan selisih *Train–Test* hanya **1,26%** (*Goodfit*).

---
## Struktur File
```text
hoaxguard-ml-app/
├── app.py                  # Source code utama aplikasi web Streamlit (UI + Inferensi)
├── hoaxguard_model.pth     # Bundel model Passive Aggressive + TF-IDF hasil training Colab
├── requirements.txt        # Daftar dependensi Python
└── README.md               # Dokumentasi proyek
```

---

## Cara Menjalankan Secara Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```
