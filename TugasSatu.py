import streamlit as st
import cv2
import numpy as np
from PIL import Image

# Judul aplikasi
st.title("Tugas 1 – Filter Spasial dengan Streamlit")
st.write("Unggah gambar grayscale, terapkan filter spasial, dan bandingkan hasilnya.")

# File uploader untuk gambar
uploaded_file = st.file_uploader("Pilih gambar (format JPG, PNG, dll.)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Membaca gambar dari uploader
    image = Image.open(uploaded_file)
    img = np.array(image.convert('L'))  # Konversi ke grayscale
    
    # Menampilkan gambar asli
    st.subheader("Gambar Asli")
    st.image(img, caption="Gambar Asli (Grayscale)", use_container_width=True)
    
    # Terapkan filter
    # 1. Mean Filter 3x3
    kernel_mean_3x3 = np.ones((3, 3), np.float32) / 9
    mean_3x3 = cv2.filter2D(img, -1, kernel_mean_3x3)
    
    # 2. Mean Filter 5x5
    kernel_mean_5x5 = np.ones((5, 5), np.float32) / 25
    mean_5x5 = cv2.filter2D(img, -1, kernel_mean_5x5)
    
    # 3. Gaussian Filter
    gaussian = cv2.GaussianBlur(img, (5, 5), 0)
    
    # 4. Sharpening (Laplacian)
    kernel_laplacian = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
    laplacian = cv2.filter2D(img, -1, kernel_laplacian)
    sharpened = cv2.add(img, laplacian)
    
    # Menampilkan hasil filter dalam kolom
    st.subheader("Hasil Filter")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.image(mean_3x3, caption="Mean Filter 3x3", use_container_width=True)
    
    with col2:
        st.image(mean_5x5, caption="Mean Filter 5x5", use_container_width=True)
    
    with col3:
        st.image(gaussian, caption="Gaussian Filter", use_container_width=True)
    
    with col4:
        st.image(sharpened, caption="Sharpening (Laplacian)", use_container_width=True)
    
    # Analisis Perbandingan
    st.subheader("Analisis Perbandingan Hasil Filter")
    st.write("""
    - **Mean Filter 3x3**: Menghasilkan blur ringan, detail tepi masih terlihat tetapi lebih halus. Cocok untuk denoising sederhana tanpa kehilangan resolusi utama.
    - **Mean Filter 5x5**: Blur lebih kuat, detail halus hilang, tepi kabur. Lebih efektif untuk mengurangi noise tetapi kurang mempertahankan detail.
    - **Gaussian Filter**: Blur alami dan halus, mirip mean tetapi dengan bobot Gaussian. Lebih estetis untuk pra-pemrosesan, mengurangi noise tanpa efek 'bloky'.
    - **Sharpening (Laplacian)**: Meningkatkan ketajaman dan kontras tepi. Kebalikan dari filter blur; berguna untuk memperbaiki gambar yang blur, tetapi bisa menambah noise jika gambar asli bising.
    
    **Kesimpulan**: Mean dan Gaussian cocok untuk mengaburkan gambar (denoising), sedangkan sharpening untuk menajamkan. Bandingkan visual: Mean 3x3 vs. 5x5 menunjukkan peningkatan blur dengan ukuran kernel; Gaussian lebih halus daripada mean; Sharpening menonjolkan detail yang hilang di filter blur.
    """)
else:
    st.write("Silakan unggah gambar untuk memulai.")
