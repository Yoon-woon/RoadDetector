import os
from PIL import Image
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms

st.set_page_config(
    page_title="Deteksi Kerusakan Jalan (Model Lokal)",
    page_icon="🛣️",
    layout="centered",
)

st.title("Identifikasi Kerusakan Jalan (Model Lokal)")
st.caption("Inferensi langsung memakai bobot PyTorch tersimpan tanpa API eksternal")

NAMA_KELAS = ["normal", "potholes"]
UKURAN_GAMBAR = 224
AMBANG_KEJELASAN = 0.60  # Batas probabilitas minimum agar dianggap cukup jelas


@st.cache_resource
def muat_model_lokal(path_bobot, perangkat):
  model = models.mobilenet_v2(weights=None)
  jumlah_fitur = model.classifier[1].in_features
  model.classifier[1] = nn.Linear(jumlah_fitur, len(NAMA_KELAS))
  bobot = torch.load(path_bobot, map_location=perangkat)
  model.load_state_dict(bobot)
  model = model.to(perangkat)
  model.eval()
  return model


transform_prediksi = transforms.Compose([
    transforms.Resize((UKURAN_GAMBAR, UKURAN_GAMBAR)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def prediksi_gambar(gambar_pil, model, perangkat):
  tensor_gambar = transform_prediksi(gambar_pil).unsqueeze(0).to(perangkat)
  with torch.no_grad():
    logit = model(tensor_gambar)
    probabilitas = torch.softmax(logit, dim=1)[0]

  indeks_tertinggi = int(torch.argmax(probabilitas).item())
  label_prediksi = NAMA_KELAS[indeks_tertinggi]
  keyakinan = float(probabilitas[indeks_tertinggi].item())
  prob_normal = float(probabilitas[0].item())
  prob_potholes = float(probabilitas[1].item())

  return {
      "label": label_prediksi,
      "keyakinan": keyakinan,
      "prob_normal": prob_normal,
      "prob_potholes": prob_potholes,
  }


with st.sidebar:
  st.header("Pengaturan Model Lokal")
  path_bobot = st.text_input("Path File Bobot (.pth)", value="best_pothole_model.pth")
  ambang_yakin = st.slider(
      "Ambang Keyakinan Minimum",
      min_value=0.50,
      max_value=0.95,
      value=AMBANG_KEJELASAN,
      step=0.05,
  )
  perangkat = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  st.write(f"**Perangkat:** `{perangkat}`")

foto_diunggah = st.file_uploader(
    "Unggah foto kondisi jalan",
    type=["jpg", "jpeg", "png", "webp"],
)

lokasi_teks = st.text_input(
    "Keterangan lokasi / catatan (opsional)",
    placeholder="Contoh: Jl. Merpati depan gang 2",
)

gambar_pil = None
if foto_diunggah is not None:
  gambar_pil = Image.open(foto_diunggah).convert("RGB")
  st.image(gambar_pil, caption="Pratinjau Foto", use_container_width=True)

tombol_proses = st.button("Jalankan Prediksi", type="primary")

if tombol_proses:
  if gambar_pil is None:
    st.warning("Silakan unggah foto jalan terlebih dahulu.")
  elif not os.path.exists(path_bobot):
    st.error(f"File bobot '{path_bobot}' tidak ditemukan di folder proyek.")
  else:
    with st.spinner("Menjalankan inferensi model lokal..."):
      model_lokal = muat_model_lokal(path_bobot, perangkat)
      hasil = prediksi_gambar(gambar_pil, model_lokal, perangkat)

      st.markdown("---")
      st.subheader("Hasil Evaluasi Sistem")

      # Logika if-else berdasarkan keyakinan model & kelas prediksi
      if hasil["keyakinan"] < ambang_yakin:
        st.info(
            "**Status: Perlu Klarifikasi / Foto Kurang Jelas "
            f"(keyakinan {hasil['keyakinan']:.1%} < {ambang_yakin:.0%})**"
        )
        st.write(
            "Model belum cukup yakin dengan kondisi pada foto. Mohon unggah "
            "foto yang lebih terang/jelas atau sertakan detail lokasi."
        )
      else:
        if hasil["label"] == "potholes":
          st.error(
              f"**Status: Kerusakan Teridentifikasi (Potholes — "
              f"{hasil['keyakinan']:.1%})**"
          )
          teks_lokasi = lokasi_teks.strip() if lokasi_teks.strip() else "Lokasi belum diisi"
          st.markdown("**Laporan & Rencana Tindakan Awal:**")
          st.write(f"- **Lokasi:** {teks_lokasi}")
          st.write("- **Tindakan:** Jadwalkan survei lapangan dan penambalan permukaan jalan berlubang.")
        else:
          st.success(
              f"**Status: Jalan Normal (Normal — {hasil['keyakinan']:.1%})**"
          )
          st.write(
              "Permukaan jalan teridentifikasi normal. Tidak perlu dibuat rencana "
              "tindakan perbaikan."
          )

      st.caption(
          f"Probabilitas -> Normal: {hasil['prob_normal']:.1%} | "
          f"Potholes: {hasil['prob_potholes']:.1%}"
      )