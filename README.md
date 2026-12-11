# CekJalan

CekJalan adalah demo UAS Data Mining II untuk klasifikasi kondisi jalan dari satu foto. Model dapat memberi lebih dari satu label: Normal, Damaged, Bumpy, dan Wet.

Dasbor menggunakan hasil [Notebook Kaggle v4](https://www.kaggle.com/code/dragonsnail67/notebook-v4-datmin). Contoh foto HP berasal dari arsip proyek dan ditautkan ke prediksi v4 berdasarkan nama berkas. Label yang ditampilkan mengikuti kunci notebook.

## Memperbarui hasil

Perbarui `hasil.json` dengan hasil eksperimen yang sudah diekspor. Struktur data saat ini memuat ringkasan pembagian data, baris metrik per model, serta label acuan dan skor foto contoh. GitHub Pages menerbitkan isi cabang `main` setelah perubahan dikirim.

## Menyalakan prediksi foto baru

1. Gunakan model yang sudah dilatih. Ekspor satu checkpoint klasifikasi ke ONNX dengan masukan RGB berbentuk `[1, 3, 224, 224]` dan empat logit keluaran.
2. Simpan model sebagai `model.onnx`. Isi `model.json` dengan nama model, urutan label yang sama dengan keluaran ekspor, normalisasi, serta ambang untuk konfigurasi yang dipakai. Jumlah dan urutan label harus sesuai dengan notebook.
3. Samakan hasil untuk beberapa foto acuan antara PyTorch dan browser sebelum mengaktifkan `available`. Browser menggunakan sigmoid lalu menerapkan aturan label dari notebook.

Skor eksperimen DINOv2-S + TTA berasal dari ensemble lima fold. Prediksi dari satu checkpoint menggunakan konfigurasi yang berbeda.
