# Corporate Liquidity & Cash Flow Risk Analytics

Klasifikasi Risiko Financial Distress & Simulator Sensitivitas Rasio Kas (Kaggle → Google Colab → GitHub → Streamlit Community Cloud)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iiijul/cashmanagement-jul/blob/main/kaggle_colab_github_streamlit.ipynb)
[![Panduan PDF](https://img.shields.io/badge/Panduan%20Replikasi-PDF-D93025?style=flat&logo=adobeacrobatreader&logoColor=white)](https://github.com/iiijul/cashmanagement-jul/blob/main/Panduan_Replikasi_Project.pdf)
[![Streamlit](https://img.shields.io/badge/Deploy-Streamlit%20Community%20Cloud-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://share.streamlit.io)

---

## Ringkasan Proyek

- **Dataset Kaggle:** [`fedesoriano/company-bankruptcy-prediction`](https://www.kaggle.com/datasets/fedesoriano/company-bankruptcy-prediction) — 6.819 perusahaan (96 kolom; 14 rasio inti likuiditas & arus kas) dengan tingkat financial distress 3,23% (220 perusahaan).
- **Output Model:** `models/liquidity_risk_model.joblib & models/model_benchmark.json`
- Model terpilih: **Logistic Regression (`QuantileTransformer`, `class_weight='balanced'`)** dari benchmark 5 model
- 5-Fold Stratified CV ROC-AUC: **92,78% ± 2,13%** · Holdout Test ROC-AUC: **94,73%**
- Recall Distress: **88,64%** · Balanced Accuracy: **86,86%** · Audit Leakage: `train_test_overlap = 0`

### Fitur Dashboard 4-Tab (`app.py`)
1. **Ringkasan & EDA** — Profil kesehatan kas 6.819 perusahaan, audit kualitas data, dan insight likuiditas.
2. **Dashboard Analitik** — Filter segmen kas & leverage, 4 KPI, dan 4 grafik Plotly interaktif.
3. **Modeling & Simulator** — Audit Leakage 4-Lapis, benchmark 5 model, Feature Importance, dan simulator sensitivitas kas.
4. **Data & Cara Replikasi** — Pratinjau data, unduh CSV, arsitektur, dan panduan replikasi.

---

## Cara Replikasi Cepat (Plug-and-Play di Google Colab, Tanpa Install Python)

Anda tidak perlu menginstal Python di laptop. Cukup ikuti 4 langkah ini:

1. **Siapkan Repository Kosong di GitHub**
   - Buat repository baru di akun GitHub Anda (misal: `cashmanagement-jul`) — **jangan centang** *"Add a README file"*.
   - Buat Personal Access Token (PAT) di **GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens**:
     - Pada **Repository access**, pilih **Only select repositories** → pilih repo baru Anda.
     - Buka dropdown **Permissions → Repository permissions → Contents** → ubah menjadi **Read and write** → klik **Generate token**, lalu **langsung salin tokennya** (`github_pat_...`) karena hanya tampil sekali.

2. **Buka Notebook & Simpan `GITHUB_TOKEN`**
   - Klik tombol **Open in Colab** di bagian atas halaman ini. *(Jika saat menjalankan sel muncul pop-up "This notebook was not authored by Google", klik **Run anyway**.)*
   - Klik ikon kunci (**Secrets**) di sidebar kiri Google Colab → tambahkan secret bernama `GITHUB_TOKEN` berisi token yang baru disalin → **aktifkan sakelar *Notebook access***.

3. **Isi Form Cell 0 & Jalankan Semua Sel**
   - Pada **Cell 0 (`Konfigurasi GitHub Anda`)**, isi `TARGET_USER` (username GitHub Anda) dan `TARGET_REPO` (nama repo kosong Anda). **Anda HANYA perlu mengisi Cell 0 — jangan ubah kode di Cell 1 sampai sel terakhir.**
   - Klik **Runtime → Run all** (atau jalankan sel satu per satu). Notebook otomatis meng-clone template lengkap (termasuk `app.py`, `requirements.txt`, dan `.streamlit/config.toml`), mengunduh dataset Kaggle, melatih model, lalu mem-push semuanya ke repo GitHub Anda dengan aman.

4. **Deploy Gratis ke Streamlit Community Cloud**
   - Buka [share.streamlit.io](https://share.streamlit.io) → login dengan GitHub → klik **Create app → Deploy a public app from GitHub**.
   - Pilih Repository `<username_anda>/cashmanagement-jul`, Branch `main`, Main file path `app.py`, lalu klik **Deploy!**.

> Ingin panduan bergambar/cetak langkah demi langkah dari nol? Baca [`Panduan_Replikasi_Project.pdf`](Panduan_Replikasi_Project.pdf).

---

## Troubleshooting Cepat

| Pesan Error | Penyebab | Solusi |
| :--- | :--- | :--- |
| `TARGET_USER belum diisi` | Form Cell 0 belum diisi | Isi username GitHub Anda di Cell 0, jalankan ulang Cell 0, lalu jalankan sel Push |
| `SecretNotFoundError` / gagal baca `GITHUB_TOKEN` | Secret belum dibuat atau akses notebook belum aktif | Buka ikon kunci (Secrets) di Colab, pastikan nama tepat `GITHUB_TOKEN` dan sakelar *Notebook access* **ON** |
| `403 Permission Denied` | Token tidak punya izin tulis atau `TARGET_USER` salah | Cek Fine-grained PAT: pilih repo target dan ubah izin **Contents** menjadi **Read and write** |
| `404 Repository Not Found` | Repo belum dibuat di GitHub atau salah eja | Buat repo terlebih dahulu di GitHub dan samakan ejaan `TARGET_REPO` |
| `fetch first` / `non-fast-forward` | Repo baru di GitHub sudah berisi README/commit awal | Centang `FORCE_PUSH_NEW_REPO = True` di Cell 0, jalankan ulang Cell 0, lalu jalankan sel Push |

---

## Menjalankan Secara Lokal (Opsional)

```bash
git clone https://github.com/iiijul/cashmanagement-jul.git
cd cashmanagement-jul
pip install -r requirements.txt
streamlit run app.py
```

---

## Struktur Repository

```text
cashmanagement-jul/
├── app.py                              # Aplikasi Streamlit 4-tab (Light/Dark Mode)
├── kaggle_colab_github_streamlit.ipynb  # Notebook end-to-end Google Colab
├── Panduan_Replikasi_Project.pdf       # Panduan replikasi lengkap untuk pemula
├── requirements.txt                    # Daftar dependensi Python
├── .streamlit/config.toml              # Konfigurasi tema dasar Light Mode
├── data/                               # Dataset CSV hasil akuisisi Kaggle
└── models/                             # Model terlatih (.joblib) & metadata benchmark
```
