# CekJalan

CekJalan adalah demo UAS Data Mining II untuk klasifikasi multilabel kondisi jalan. Satu foto bisa mendapat beberapa label dari Normal, Damaged, Bumpy, dan Wet.

## Data di web

Dasbor memakai hasil [Notebook Kaggle V5](https://www.kaggle.com/code/dragonsnail67/notebook-v5-adit-punya). ConvNeXt-Tiny + TTA terpilih dengan Macro F1 OOF 0,890 dan Macro F1 test 0,868. OOF adalah prediksi pada bagian validasi setiap fold. Pada test dan foto HP, V5 merata-ratakan skor sigmoid dari lima model fold dan empat versi foto per model.

`hasil.json` memuat metrik dari `hasil_v41/ringkasan_akhir.csv`, konfigurasi dari `hasil_v41/model_terbaik.json`, dan 54 foto. Label acuan berasal dari `data/kunci_jawaban.csv` pada [dataset V5](https://www.kaggle.com/datasets/dragonsnail67/dataset-data-mining-2). Prediksi memakai `test_tta` dan `hp_tta` dari `hasil_v41/cv_ConvNeXt-Tiny.npz`. Thumbnail berasal dari baris yang sama pada `hasil_v41/X_2918.npy`. Galeri memuat 40 contoh test yang mencakup delapan kombinasi label acuan dan seluruh 14 foto HP. GitHub Pages menerbitkan cabang `main`.

## Prediksi foto baru

Tab Coba Foto menyediakan pratinjau lokal. Prediksi untuk unggahan baru memerlukan ekspor ONNX untuk V5.

1. Ekspor lima checkpoint `model_ConvNeXt-Tiny_fold*.pt` sebagai satu graph ONNX dengan masukan RGB ternormalisasi `[1, 3, 224, 224]`. Samakan preprocessing dengan notebook. Graph merata-ratakan skor setelah sigmoid untuk lima fold dan empat variasi TTA, lalu mengeluarkan empat probabilitas sesuai urutan label di `model.json`.
2. Simpan graph sebagai `model.onnx`. Cocokkan hasil browser dengan skor dari notebook sebelum mengubah `available` ke `true`.

Browser menerapkan ambang per label. Jika Damaged atau Bumpy lolos, Normal dikeluarkan. Jika semua skor di bawah ambang, label dengan skor tertinggi dipilih, termasuk Wet bila skornya paling tinggi.
