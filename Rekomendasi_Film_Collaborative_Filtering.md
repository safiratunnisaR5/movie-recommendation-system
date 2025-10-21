# Laporan Proyek Machine Learning - Safiratun Nisa

## Project Overview

Dalam era digital, platform streaming film seperti Netflix, Disney+, dan Vidio bersaing untuk mempertahankan pengguna dengan menyediakan konten yang relevan dan personal. Namun, banyak pengguna merasa kesulitan menemukan film yang sesuai preferensi mereka karena banyaknya pilihan.

**Masalah nyata yang dihadapi:**

- Pengguna menghabiskan terlalu banyak waktu mencari film yang mereka sukai, menyebabkan pengalaman pengguna menurun dan potensi churn meningkat.
- Platform menghadapi tantangan dalam menyarankan film yang benar-benar relevan tanpa data konten mendalam.

**Siapa yang terdampak:**

- Pengguna individu yang merasa tidak puas dengan rekomendasi.
- Tim produk dan data di perusahaan streaming karena metrik engagement menurun.

**Mengapa penting sekarang:**

- Data pengguna terus bertambah dan semakin kompleks.
- Persaingan antar platform semakin ketat, sistem rekomendasi yang baik menjadi faktor kunci untuk mempertahankan pelanggan.

**Referensi:**

J. Bobadilla et al., *"Recommender systems survey,"* Knowledge-Based Systems, vol. 46, pp. 109–132, 2013.  
<https://doi.org/10.1016/j.knosys.2013.03.012>

---

## Business Understanding

### Problem Statements

- Pengguna sering merasa tidak puas dengan rekomendasi film karena sistem tidak memahami preferensi mereka secara akurat.
- Banyak pengguna kesulitan menemukan film baru yang relevan dengan minat mereka.

### Goals

- Meningkatkan relevansi rekomendasi film dengan menerapkan User-Based Collaborative Filtering dan mencapai Precision@5 ≥ 40%.
- Meningkatkan engagement pengguna dan menurunkan waktu pencarian film dengan menyediakan 5 rekomendasi yang relevan.

### Solution Statements

- **Pendekatan 1**: User-Based Collaborative Filtering dengan cosine similarity untuk menemukan pengguna yang mirip berdasarkan rating.
- **Pendekatan 2 (pengembangan ke depan)**: Matrix Factorization untuk meningkatkan akurasi dengan menangkap hubungan laten antar pengguna dan film.

---

## Data Understanding

Dataset diambil dari **MovieLens (Full Dataset)**  
URL: [https://grouplens.org/datasets/movielens/](https://grouplens.org/datasets/movielens/)

### ratings.csv

- Ukuran: **1.337.986 baris**, 4 kolom
- Kolom:
  - `userId`: ID unik pengguna
  - `movieId`: ID unik film
  - `rating`: rating dari 0.5 hingga 5.0
  - `timestamp`: waktu pemberian rating

### movies.csv

- Ukuran: **87.585 baris**, 3 kolom
- Kolom:
  - `movieId`: ID unik film
  - `title`: Judul film
  - `genres`: Genre film yang dipisahkan dengan tanda `|`

**Kondisi Data:**

- Tidak ditemukan nilai kosong.
- Tidak ada data duplikat.
- Distribusi rating condong ke nilai tinggi (4–5).

---

## Data Preparation

 Menggabungkan data **ratings** dan **movies** menggunakan `pd.merge()` berdasarkan kolom `movieId`. Hal ini dilakukan untuk mendapatkan informasi judul film yang sesuai dengan rating yang diberikan oleh pengguna.
- Membagi data hasil penggabungan menjadi **data latih (80%)** dan **data uji (20%)** menggunakan `train_test_split`.
- Menggunakan representasi **sparse matrix (`csr_matrix`)** untuk efisiensi memori saat membentuk matriks pengguna-film.
- Membuat **matriks pengguna-film** dari data rating latih, dengan pivot: `userId` sebagai baris, `movieId` sebagai kolom, dan `rating` sebagai nilai.
- Nilai yang tidak terisi pada matriks diisi dengan **nol (0)** sebagai representasi bahwa pengguna belum memberikan rating pada film tersebut.


---

## Modeling

**Model:** User-Based Collaborative Filtering  
**Algoritma Similarity:** Cosine Similarity

### Langkah-langkah:

1. Buat matriks pengguna x film dari data rating.
2. Hitung kemiripan antar pengguna menggunakan cosine similarity.
3. Untuk pengguna target:
   - Identifikasi pengguna-pengguna paling mirip.
   - Gunakan rating mereka untuk memprediksi film yang belum ditonton.
   - Rekomendasikan film dengan prediksi rating tertinggi.

### Parameter:

- Jumlah pengguna mirip: 5
- Threshold rating relevan: ≥ 4.0
- Jumlah rekomendasi: 5

### Hasil Rekomendasi (Contoh untuk User ID 2):

| Judul Film                  | Prediksi Rating |
|----------------------------|------------------|
| Ghost (1990)                | 4.01             |
| Dances with Wolves (1990)   | 3.42             |
| Jurassic Park (1993)        | 3.42             |
| Client, The (1994)          | 3.01             |
| Maverick (1994)             | 2.78             |
---

## Evaluation

### Metrik Evaluasi: Precision@5

Precision@5 mengukur proporsi film relevan (rating ≥ 4.0 di data test) dari 5 film yang direkomendasikan.

### Hasil:

- **Precision@5 = 0.00** → Tidak ada film yang direkomendasikan yang mendapat rating ≥ 4.0 dari pengguna pada data uji.

### Interpretasi:

- Sistem belum memberikan hasil yang memuaskan pada eksperimen ini.
- Hal ini dapat disebabkan oleh:
  - Data sangat sparse (banyak nilai kosong dalam matriks)
  - Jumlah pengguna mirip terlalu sedikit
  - Nilai threshold terlalu tinggi
- Perlu dilakukan tuning parameter dan pengujian metode lain untuk hasil yang lebih baik.

---

## Kesimpulan dan Pengembangan

Sistem rekomendasi berhasil dibangun menggunakan pendekatan User-Based Collaborative Filtering. Namun, hasil evaluasi Precision@5 menunjukkan bahwa model masih belum memberikan rekomendasi yang relevan secara konsisten.

### Pengembangan ke depan:

- Implementasi matrix factorization (contoh: Alternating Least Squares)
- Membangun sistem hybrid dengan content-based filtering
- Optimasi performa dan komputasi untuk dataset yang lebih besar
- Penanganan cold start dengan integrasi data tambahan seperti metadata film atau profil pengguna

---

*---Ini adalah bagian akhir laporan---*
