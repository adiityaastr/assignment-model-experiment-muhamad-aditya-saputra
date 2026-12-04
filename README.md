# AI Model Experiment & Evaluation — Sentiment Analysis Ulasan Pelanggan

Membandingkan **model klasik Machine Learning (Scikit-learn)** dan **LLM API (Gemini)** untuk mengklasifikasikan sentimen ulasan pelanggan e-commerce (positif/negatif).

## 1. Problem Statement
- **Objective:** tim produk e-commerce ingin mengklasifikasikan sentimen ulasan pelanggan secara otomatis di halaman produk, dan butuh rekomendasi pendekatan berbasis data sebelum masuk produksi.
- **Target/label:** kolom `sentiment` dengan dua kelas: `positif` dan `negatif`.
- **Batasan/asumsi:**
  - Hanya memakai dataset yang dibagikan (`data/customer_reviews_sentiment.csv`), tidak diubah.
  - Klasifikasi biner (tanpa kelas netral), ulasan berbahasa Indonesia.
  - Kedua pendekatan dievaluasi pada test set yang sama (20%, stratified, `random_state=42`).
  - Gemini dipakai lewat free tier (batas 15 request/menit).

## 2. Dataset
- 200 baris, kolom: `review_id`, `product_name`, `review_text`, `sentiment`.
- Distribusi label: 110 positif, 90 negatif (cukup seimbang).
- Hanya **40 kalimat unik**; 39 dari 40 teks di test set juga muncul di train set.

## 3. Ringkasan Eksperimen
| | Pendekatan 1 — Model Klasik | Pendekatan 2 — LLM API |
|---|---|---|
| Metode | TF-IDF (unigram+bigram) + Logistic Regression | Gemini `gemini-3.5-flash-lite`, prompt few-shot (4 contoh buatan sendiri) |
| Training | 160 data latih | Tanpa training |
| Parameter | `max_iter=1000` | `temperature=0` (jawaban konsisten untuk klasifikasi), `max_output_tokens=10` (cukup 1 kata, hemat biaya) |
| Post-processing | - | Normalisasi output (lowercase, strip, mapping ke `positif`/`negatif`) |

> Catatan: model `gemini-2.0-flash` di starter notebook dan `gemini-2.5-flash` sudah tidak tersedia saat eksperimen, sehingga dipakai `gemini-3.5-flash-lite`.

## 4. Hasil Evaluasi (test set, 40 data)
Precision, Recall, dan F1 memakai macro average.

| Model | Accuracy | Precision | Recall | F1-Score | Waktu inferensi 40 data |
|---|---|---|---|---|---|
| Model Klasik (TF-IDF + LR) | 1.00 | 1.00 | 1.00 | 1.00 | ~0.001 detik |
| LLM API (gemini-3.5-flash-lite) | 1.00 | 1.00 | 1.00 | 1.00 | ~288 detik* |

\* termasuk jeda 4.5 detik/request karena rate limit free tier.

**Confusion matrix** (kedua model sama): 18 negatif benar, 22 positif benar, 0 salah.

![Confusion Matrix](documentation/model_comparison_summary.png)

**Interpretasi:** kedua model menebak benar semua ulasan (tidak ada false positive maupun false negative). Namun skor model klasik terlalu optimis karena hampir semua teks test sudah ada di data latih.

**Uji tambahan — 6 ulasan baru di luar dataset** (slang, negasi, sarkasme):

| Model | Accuracy |
|---|---|
| Model Klasik | 0.83 (salah pada "Kirimnya kilat, besok pagi sudah nyampe." → diprediksi negatif) |
| LLM API | 1.00 |

## 5. Analisis Trade-off dan Limitation
| Aspek | Model Klasik | LLM API (Gemini) |
|---|---|---|
| Performa test set | 100% | 100% |
| Performa ulasan baru | 83% | 100% |
| Effort | Perlu data berlabel + training | Tanpa training, cukup prompt |
| Kecepatan | Sangat cepat (milidetik) | Lambat (~1-3 detik/request) + rate limit |
| Biaya | Gratis setelah training | Bayar per token / kuota terbatas |
| Ketergantungan | Offline, tanpa pihak ketiga | Internet, API key, model bisa di-deprecate |

**Limitation model klasik:** data leakage dari teks duplikat, tidak paham kata di luar kosakata latih, data latih kecil.
**Limitation LLM API:** lambat dan terkena rate limit (429), output teks bebas perlu dinormalisasi, ada biaya, versi model bisa berubah/dihapus.

## 6. Rekomendasi Technical Approach
**Kembangkan LLM API (Gemini) sebagai pendekatan utama, dengan model klasik sebagai baseline/fallback.**

1. **Generalisasi lebih baik** — sama-sama 100% di test set, tetapi Gemini tetap 100% di ulasan baru sedangkan model klasik turun ke 83%. Ulasan nyata penuh slang, typo, dan sarkasme.
2. **Tanpa data berlabel** — bisa langsung dipakai tanpa mengumpulkan dan melabeli ribuan ulasan.
3. **Tidak perlu real-time** — sentimen cukup dihitung sekali saat ulasan masuk (batch/async), sehingga latensi beberapa detik masih wajar.

Untuk menekan biaya dan risiko: pakai model *lite*, `temperature=0`, simpan hasil prediksi (cache), dan gunakan model klasik sebagai fallback saat API bermasalah atau volume sangat besar. Langkah berikutnya: evaluasi ulang dengan data ulasan asli yang lebih beragam dan tidak duplikat.

## 7. Struktur Project
```
model-experiment-assignment/
├── data/
│   └── customer_reviews_sentiment.csv
├── notebook/
│   └── experiment_notebook.ipynb
├── documentation/
│   └── model_comparison_summary.png
├── README.md
└── requirements.txt
```

## 8. Cara Menjalankan
1. Install dependency:
   ```bash
   pip install -r requirements.txt
   ```
2. Buat file `.env` di root project (jangan di-commit):
   ```
   GEMINI_API_KEY=isi_api_key_anda
   ```
   API key bisa dibuat di https://aistudio.google.com/apikey
3. Jalankan notebook:
   ```bash
   cd notebook
   jupyter notebook experiment_notebook.ipynb
   ```
   Lalu *Run All*. Bagian LLM butuh sekitar 5 menit karena ada jeda antar request (free tier).
