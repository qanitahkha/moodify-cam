# Perubahan dari Versi UAS

| Bagian | Sebelumnya (UAS) | Sekarang | Alasan |
| :--- | :--- | :--- | :--- |
| Tampilan | Satu halaman polos | Tema gelap, tab, kartu hasil | Lebih mudah dipakai |
| Lagu | 3 lagu tetap per emosi | Puluhan lagu, filter jenis, acak, link YouTube & Spotify | Tidak monoton |
| Tujuan musik | Mengikuti emosi | Bisa temani atau ubah suasana | Pengguna punya pilihan |
| Koreksi | Tidak ada | Mood bisa dipilih manual | Model hanya ~60% akurat |
| CLAHE | Mode banding selalu memakainya | Otomatis saat gelap | Gambar terang tidak perlu diubah |
| Prediksi | Satu kali | Rata-rata dengan cermin (TTA) | Lebih stabil (dampak belum diukur) |
| Perbandingan | Selisih keyakinan antar kelas yang bisa berbeda | Grafik per kelas | Perbandingan lebih adil |
| Riwayat | Tidak ada | Riwayat mood per sesi + unduh CSV | Melihat pola |
| Evaluasi training | Bobot dipilih dari data uji | Validation set terpisah | Angka lebih jujur |
| Overfitting | Augmentasi flip saja | Augmentasi, class weight, label smoothing, early stopping | Mengurangi overfitting (belum dilatih penuh) |
