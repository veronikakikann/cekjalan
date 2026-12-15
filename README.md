# CekJalan

CekJalan adalah demo UAS Data Mining II untuk klasifikasi multilabel kondisi jalan. Satu foto bisa mendapat beberapa label dari Normal, Damaged, Bumpy, dan Wet.

## Data di web

Dasbor memakai hasil [Notebook Kaggle V5 Dua](https://www.kaggle.com/code/dragonsnail67/datmin-kelompok-j-sd-a1?scriptVersionId=383143295). DINOv2-S tanpa TTA terpilih dengan Macro F1 OOF 0,893 dan Macro F1 test 0,866. OOF adalah prediksi pada bagian validasi setiap fold. Pada test dan foto HP, model terpilih merata-ratakan skor sigmoid dari lima model fold.

`hasil.json` memuat metrik dari `hasil_v41/ringkasan_akhir.csv`, konfigurasi dari `hasil_v41/model_terbaik.json`, hasil evaluasi dan 54 contoh foto. Label acuan berasal dari `data/kunci_jawaban.csv` pada [dataset V5 Dua](https://www.kaggle.com/datasets/dragonsnail67/dataset-data-mining-2). Skor berasal dari array `test` dan `hp` di `hasil_v41/cv_DINOv2-S.npz`. Empat confusion matrix dihitung dari seluruh set test menggunakan ambang model terpilih. Galeri memuat 40 contoh test yang mencakup delapan kombinasi label acuan dan seluruh 14 foto HP. GitHub Pages menerbitkan cabang `main`.

## Prediksi foto baru

Tab Coba Foto menyediakan pratinjau lokal. Prediksi untuk unggahan baru memerlukan ekspor ONNX model V5 Dua.

1. Ekspor lima checkpoint `model_DINOv2-S_fold*.pt` sebagai satu graph ONNX dengan masukan RGB ternormalisasi `[1, 3, 224, 224]`. Samakan preprocessing dengan notebook. Graph merata-ratakan skor setelah sigmoid untuk lima fold pada foto yang sama, lalu mengeluarkan empat probabilitas sesuai urutan label di `model.json`.
2. Simpan graph sebagai `model.onnx`. Cocokkan hasil browser dengan skor dari notebook sebelum mengubah `available` ke `true`.

Browser menerapkan ambang per label. Jika Damaged atau Bumpy lolos, Normal dikeluarkan. Jika semua skor di bawah ambang, label dengan skor tertinggi dipilih, termasuk Wet bila skornya paling tinggi.
