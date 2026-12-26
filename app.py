"""Moodify Cam: jalankan dengan `streamlit run app.py`."""
import hashlib
import os
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

import core
from music import EMOJI, LANGS, LIFT, MUSIC_DB, links, pick

MODEL_PATH = os.getenv("MODEL_PATH", "best_model.pth")
DARK_LUMA = 90   # mode Otomatis: CLAHE aktif jika luminansi di bawah nilai ini
MIN_CONF = 0.50  # di bawah ini hasil ditandai kurang yakin

st.set_page_config(page_title="Moodify Cam", page_icon="🎵", layout="wide")
st.markdown("""<style>
.hero{padding:28px 32px;border-radius:20px;background:linear-gradient(120deg,#6D28D9,#DB2777);color:#fff;margin-bottom:18px}
.hero h1{margin:0;padding:0;color:#fff}.hero p{margin:6px 0 0;opacity:.92}
.result{padding:22px;border-radius:18px;background:#221C35;border:1px solid #4C3D7A;text-align:center;margin-bottom:12px}
.result .e{font-size:64px;line-height:1.1}.result .n{font-size:30px;font-weight:700}
</style>
<div class="hero"><h1>🎵 Moodify Cam</h1><p>Foto ekspresimu, temukan lagu yang pas dengan suasana hatimu.</p></div>""",
            unsafe_allow_html=True)


@st.cache_resource
def get_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes = core.load_model(MODEL_PATH, device)
    return model, classes, device


with st.sidebar:
    st.header("Pengaturan")
    use_crop = st.toggle("Potong wajah otomatis", True)
    clahe_mode = st.radio("Peningkatan cahaya (CLAHE)", ["Otomatis", "Selalu", "Mati"], horizontal=True)
    clip = st.slider("Kekuatan CLAHE", 1.0, 4.0, 2.5, 0.5)
    st.divider()
    st.caption("🔒 Foto diproses oleh aplikasi ini dan tidak disimpan ke file.")

if not os.path.exists(MODEL_PATH):
    st.error(f"File model `{MODEL_PATH}` belum ada. Unduh dari halaman Releases (lihat README).")
    st.stop()

history = st.session_state.setdefault("history", [])
tab_scan, tab_history, tab_about = st.tabs(["📸 Deteksi", "📈 Riwayat Mood", "ℹ️ Tentang"])

with tab_about:
    st.markdown("""**Alur:** deteksi wajah → CLAHE → ResEmoteNet → Grad-CAM → rekomendasi musik.

**Perlu diketahui:** akurasi model pada data uji FER2013 sekitar **60%**, jadi tebakannya bisa salah.
Kamu bisa mengoreksi mood secara manual. Ini bukan alat diagnosis kondisi psikologis.""")

with tab_scan:
    source = st.radio("Sumber gambar", ["📷 Kamera", "🖼️ Unggah foto"], horizontal=True)
    file = (st.camera_input("Ambil foto") if source.endswith("Kamera")
            else st.file_uploader("Pilih foto", type=["jpg", "jpeg", "png"]))
    if file is None:
        st.info("Hadapkan wajah ke kamera, atau unggah foto untuk mulai.")
    else:
        model, classes, device = get_model()
        with st.spinner("Membaca ekspresi..."):
            rgb = np.array(ImageOps.exif_transpose(Image.open(file)).convert("RGB"))
            face, found = core.detect_and_crop_face(rgb) if use_crop else (rgb, True)
            luma = core.luminance(face)
            enhanced = core.apply_clahe(face, clip)
            use_clahe = clahe_mode == "Selalu" or (clahe_mode == "Otomatis" and luma < DARK_LUMA)
            used = enhanced if use_clahe else face
            probs = core.predict(model, device, used)
            order = np.argsort(probs)[::-1]
            top, second = int(order[0]), int(order[1])
            cam = core.gradcam(model, device, used, top)
        name = classes[top]

        key = hashlib.md5(file.getvalue()).hexdigest()
        if not any(h["id"] == key for h in history):
            history.append({"id": key, "Waktu": datetime.now().strftime("%H:%M:%S"),
                            "Emosi": name, "Keyakinan (%)": round(float(probs[top]) * 100, 1)})
        if not found:
            st.warning("Wajah tidak terdeteksi, jadi memakai gambar penuh. Hasilnya kurang bisa dipercaya.")

        left, right = st.columns([1, 1.4])
        with left:
            st.markdown(f'<div class="result"><div class="e">{EMOJI[name]}</div>'
                        f'<div class="n">{name}</div>keyakinan {probs[top]:.1%}<br>'
                        f'<small>kemungkinan lain: {classes[second]} ({probs[second]:.1%})</small></div>',
                        unsafe_allow_html=True)
            if probs[top] < MIN_CONF:
                st.info("Model kurang yakin. Coba foto ulang atau pilih mood sendiri di bawah.")
        with right:
            for i in order[:4]:
                st.progress(float(probs[i]), text=f"{EMOJI[classes[i]]} {classes[i]} · {probs[i]:.1%}")

        with st.expander("🔍 Lihat cara model membaca wajahmu"):
            c1, c2, c3 = st.columns(3)
            c1.image(face, caption=f"Asli (luminansi {luma:.0f})", use_container_width=True)
            c2.image(used, caption="Masukan model" + (" + CLAHE" if use_clahe else ""), use_container_width=True)
            c3.image(cam, caption="Grad-CAM: merah = paling diperhatikan", use_container_width=True)
            table = pd.DataFrame({"Tanpa CLAHE (%)": core.predict(model, device, face),
                                  "Dengan CLAHE (%)": core.predict(model, device, enhanced)}, index=classes)
            st.bar_chart(table * 100, stack=False)

        st.divider()
        st.subheader("🎧 Playlist untukmu")
        a, b = st.columns(2)
        mood = a.selectbox("Mood (ganti kalau tebakan kurang pas)", classes, index=top, key=f"mood-{key}")
        goal = b.radio("Tujuan", ["Temani mood-ku", "Bantu ubah suasana"], horizontal=True)
        target = LIFT.get(mood, mood) if goal.startswith("Bantu") else mood
        langs = st.multiselect("Jenis lagu", LANGS, default=LANGS)
        n = st.slider("Jumlah lagu", 3, 10, 6)
        if st.button("🔀 Acak lagu lain"):
            st.session_state.seed = st.session_state.get("seed", 0) + 1
        info = MUSIC_DB[target]
        st.caption(f"{info['vibe']} · target tempo {info['bpm']}")
        if not langs:
            st.info("Pilih minimal satu jenis lagu.")
        cols = st.columns(2)
        for i, track in enumerate(pick(target, langs, n, f"{key}-{st.session_state.get('seed', 0)}")):
            yt, sp = links(track)
            with cols[i % 2].container(border=True):
                st.markdown(f"**{track}**  \n[▶ YouTube]({yt}) · [🟢 Spotify]({sp})")

with tab_history:
    if not history:
        st.info("Belum ada riwayat di sesi ini.")
    else:
        df = pd.DataFrame(history).drop(columns="id")
        st.bar_chart(df["Emosi"].value_counts())
        st.dataframe(df, hide_index=True)
        st.download_button("⬇️ Unduh CSV", df.to_csv(index=False), "riwayat_mood.csv", "text/csv")
        if st.button("Hapus riwayat"):
            history.clear()
            st.rerun()
