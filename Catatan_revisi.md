# Catatan revisi naskah JAIC (BiLSTM + GloVe + Additive Attention)

Semua bagian yang **di-highlight kuning** di naskah dan di response letter adalah angka/data yang harus diisi atau dicek dari eksperimen dan kode kalian sendiri. Jangan kirim naskah ke jurnal sebelum semua highlight kuning hilang.

## 1. Jalankan eksperimen tambahan (wajib, diminta Reviewer A dan B)
File: `jaic_revision_experiments.py` (jalankan di Google Colab dengan GPU T4, sekitar 2 jam).
Sebelum dijalankan, samakan dulu fungsi preprocessing, file GloVe, dan pengaturan TF-IDF dengan notebook asli kalian supaya angka barunya sebanding dengan angka lama.

| Output skrip | Dipakai untuk mengisi |
|---|---|
| `class_distribution.csv` | Tabel 1 (kolom Final count dan Final %), kalimat "kurang dari x.x poin persen" di 2.3 |
| `split_audit.json` | Paragraf leakage di 2.3 (jumlah teks test yang sama dengan train), kolom Support di Tabel 6 |
| `model_summary.txt` | Jumlah parameter (Tabel 3, paragraf 3 Pendahuluan: "about 6.6 million") |
| `summary_mean_sd.csv` | Tabel 5, abstrak, Tabel 10 baris "This study", Kesimpulan |
| `per_class_mean.csv` | Tabel 8 (kolom oversampling dan focal loss), Tabel 9 |
| `stats_tests.json` | Paragraf setelah Tabel 4, Section 3.5, Kesimpulan (nilai p) |
| `error_examples.csv` | Tabel 7: baca contoh, lalu tulis **parafrase** (jangan kutip teks asli) dan penyebabnya |
| `fig2_learning_curves.png` | Ganti Figure 2 (gambar lama resolusinya rendah, 720 px) |
| Class weights (dicetak di log) | Section 2.6 ("weight of about x.xx") |

Setelah angka terisi, tulis ulang kalimat contoh yang di-highlight (misalnya "Describe the result, for example: ...") sesuai hasil sebenarnya. Kalau hasilnya ternyata attention **tidak** signifikan, tulis apa adanya; naskah sudah disusun supaya tetap valid apa pun hasilnya.

## 2. Hal yang perlu dicek dari kode/log asli
- **Epoch tidak konsisten.** Teks lama menyebut validasi terbaik di epoch 5 dan berhenti di epoch 10, tetapi Figure 2 lama hanya punya 9 titik (sumbu 0–8) dengan puncak di indeks 3 (epoch ke-4). Isi angka epoch di 3.1 dari log yang benar.
- Definisi duplikat: baris identik penuh atau pasangan statement–label (2.3).
- Padding/truncation (`post`/`pre`), file GloVe (`glove.6B.300d` atau `glove.840B.300d`), dan cara inisialisasi kata yang tidak ada di GloVe (2.4).
- Hiperparameter baseline TF-IDF (2.7). Kalau berbeda dari yang tertulis, ganti.
- Seed split yang dipakai di run asli (2.4). Kalau tidak diketahui, pakai seed 42 di skrip dan jelaskan bahwa run referensi adalah run lama.

## 3. Metadata penulis
- Nama penulis, urutan, afiliasi, alamat, email, ORCID, dan tabel CRediT (Author Contributions) masih placeholder. Isi sama persis dengan data di sistem OJS.
- Footer halaman ganjil sekarang berisi "Attention-Based BiLSTM for Mental Health Text Classification (Rahmadhani)". Ganti nama belakangnya kalau penulis pertama berbeda.
- Judul diganti menjadi 9 kata karena pedoman JAIC membatasi judul sekitar 10–12 kata. Kalau judul berubah, perbarui juga judul di metadata OJS saat upload revisi.
- Link GitHub kode di bagian Data & Code Availability.
- Funding dan Acknowledgements: isi atau hapus.

## 4. Referensi yang perlu dicek manual
- [10] Thekkekara et al. 2024 (Expert Systems with Applications): nomor volume belum terisi.
- [12] Putra et al. 2026 (Scientific Reports): saya tidak menemukan artikel ini lewat pencarian web. Pastikan DOI-nya benar sebelum dikirim.
- [26] Branwen dan Emigawaty 2025 (JAIC): header PDF-nya juga menyebut penulis ketiga (Abd Mizwar A. Rahim). Cek daftar penulis di halaman artikel JAIC.

## 5. Pernyataan penggunaan AI generatif
Checklist JAIC meminta pengungkapan penggunaan AI generatif "where applicable". Karena revisi ini dibantu AI, cek apakah form submission meminta pernyataan tersebut, lalu isi sesuai kebijakan jurnal.
