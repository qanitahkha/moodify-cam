<div align="center">

# 🎵 Moodify Cam
**Ekspresi wajahmu, playlist-mu.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

</div>

Aplikasi yang membaca ekspresi wajah dari kamera atau foto, lalu merekomendasikan musik sesuai suasana hati. Final Project Machine Learning, Teknik Informatika, Universitas Negeri Surabaya.

## Fitur
- Kamera langsung atau unggah foto
- 7 emosi dengan ResEmoteNet (CNN + Squeeze-and-Excitation + Residual)
- CLAHE otomatis untuk foto redup
- Grad-CAM untuk melihat area wajah yang diperhatikan model
- Playlist Indonesia, Barat, dan instrumental dengan link YouTube dan Spotify
- Pilih musik untuk menemani atau mengubah suasana
- Riwayat mood per sesi, bisa diunduh

## Cara Kerja
`Foto/Kamera → Deteksi wajah (Haar Cascade) → CLAHE → ResEmoteNet → Grad-CAM → Rekomendasi musik`

Tujuh kelas emosi: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise.

## Hasil (versi UAS)
Dilatih pada FER2013, 25 epoch, GPU T4.

| Metrik | Nilai |
| :--- | :--- |
| Akurasi | 60,37% |
| Macro F1 | 0,5828 |
| Weighted F1 | 0,6000 |

![Kurva training](assets/training_curves.png)

<img src="assets/confusion_matrix.png" width="520" alt="Confusion matrix">

**Uji webcam di ruang redup:** CLAHE mengubah prediksi pose Angry, Fear, dan Disgust dari Neutral menjadi sesuai pose. Uji ini hanya 1 subjek dengan 1 foto per pose, jadi belum bisa digeneralisasi.

### Keterbatasan
- Akurasi masih di bawah paper ResEmoteNet (79,79%).
- Overfitting: akurasi latih sekitar 85%, sedangkan akurasi uji sekitar 60%.
- Bobot terbaik dipilih memakai data uji, sehingga 60,37% cenderung optimistis.
- Kelas Disgust sangat sedikit (1,5% data).
- Deteksi wajah gagal saat wajah tertutup masker dan tangan.

## Pengembangan Setelah UAS
**Aplikasi:** tampilan baru, lebih banyak lagu, koreksi mood, TTA, riwayat. Rinciannya di [CHANGELOG](docs/CHANGELOG.md).

**Pelatihan (`train.py`)**
- Validation set terpisah dari data uji
- Augmentasi lebih kuat, class weight, label smoothing
- OneCycleLR, early stopping, resume training

> `train.py` versi baru **belum dilatih penuh**, jadi angka di atas masih hasil versi UAS.

Pengembangan setelah UAS dibantu AI (Claude).

## Menjalankan
1. Unduh `best_model.pth` dari halaman **Releases** dan letakkan di folder utama.
2. Jalankan:
```bash
pip install -r requirements.txt
streamlit run app.py
```

### Melatih ulang
Unduh [FER2013](https://www.kaggle.com/datasets/msambare/fer2013), ekstrak ke `data/`, lalu:
```bash
python train.py --data data
```

## Demo
![Tampilan awal](assets/demo1.png)
![Hasil deteksi](assets/demo2.png)
![Playlist](assets/demo3.png)

## Tim
Proyek kelompok UAS. Ide dan pengembangan kode oleh **Qanitah Khaula A.**.

Anggota kelompok: Qanitah Khaula A., Zakia Minhatul Maula, Desty Putri Puspitasari, Bunga Arliana Nabila S.

## Kredit
Arsitektur ResEmoteNet (`approach/ResEmoteNet.py`) berasal dari [ArnabKumarRoy02/ResEmoteNet](https://github.com/ArnabKumarRoy02/ResEmoteNet), lisensi MIT (lihat `LICENSE`).

Roy, A. K., dkk. (2025). *ResEmoteNet: Bridging Accuracy and Loss Reduction in Facial Emotion Recognition.* IEEE Signal Processing Letters, 32, 491–495.
