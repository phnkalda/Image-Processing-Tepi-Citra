import streamlit as st
import cv2
import numpy as np
from PIL import Image

# Judul aplikasi
st.title("Tugas 2 – Edge Detection dengan Streamlit")
st.write("Unggah gambar grayscale, terapkan metode edge detection, dan bandingkan hasilnya.")

# File uploader untuk gambar
uploaded_file = st.file_uploader("Pilih gambar (format JPG, PNG, dll.)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Membaca gambar dari uploader
    image = Image.open(uploaded_file)
    img = np.array(image.convert('L'))  # Konversi ke grayscale
    
    # Menampilkan gambar asli
    st.subheader("Gambar Asli")
    st.image(img, caption="Gambar Asli (Grayscale)", use_container_width=True)
    
    # Terapkan metode edge detection
    # 1. Sobel
    sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    sobel = cv2.magnitude(sobelx, sobely)
    sobel = cv2.convertScaleAbs(sobel)  # Konversi ke uint8 untuk tampilan
    
    # 2. Prewitt (manual, karena tidak ada built-in)
    kernel_prewitt_x = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float32)
    kernel_prewitt_y = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], np.float32)
    prewitt_x = cv2.filter2D(img, -1, kernel_prewitt_x)
    prewitt_y = cv2.filter2D(img, -1, kernel_prewitt_y)
    prewitt = cv2.magnitude(prewitt_x.astype(np.float32), prewitt_y.astype(np.float32))
    prewitt = cv2.convertScaleAbs(prewitt)  # Konversi ke uint8
    
    # 3. Laplacian
    laplacian = cv2.Laplacian(img, cv2.CV_64F)
    laplacian = cv2.convertScaleAbs(laplacian)  # Konversi ke uint8
    
    # 4. Canny
    canny = cv2.Canny(img, 100, 200)  # Threshold rendah 100, tinggi 200
    
    # Menampilkan hasil edge detection dalam kolom
    st.subheader("Hasil Edge Detection")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.image(sobel, caption="Sobel", use_container_width=True)
    
    with col2:
        st.image(prewitt, caption="Prewitt", use_container_width=True)
    
    with col3:
        st.image(laplacian, caption="Laplacian", use_container_width=True)
    
    with col4:
        st.image(canny, caption="Canny", use_container_width=True)
    
    # Analisis Perbedaan Karakteristik
    st.subheader("Analisis Perbedaan Karakteristik Metode Edge Detection")
    st.write("""
    - **Sobel**: Menggunakan kernel dengan bobot (pusat lebih berpengaruh), mendeteksi gradien horizontal dan vertikal. Hasilnya halus, baik untuk tepi diagonal, tetapi sensitif terhadap noise. Cocok untuk aplikasi umum seperti pengolahan gambar medis atau robotika.
    
    - **Prewitt**: Mirip Sobel, tetapi bobot kernel seragam (tanpa penekanan pusat). Mendeteksi tepi dengan gradien sederhana, hasilnya lebih kasar daripada Sobel, kurang akurat untuk tepi halus, tetapi lebih cepat secara komputasi. Lebih baik untuk deteksi tepi dasar.
    
    - **Laplacian**: Berdasarkan derivatif kedua, mendeteksi perubahan intensitas tajam (tepi dan sudut). Sangat sensitif terhadap noise, sering menghasilkan tepi ganda atau artefak. Biasanya digunakan sebagai bagian dari sharpening atau deteksi tepi lanjutan, bukan standalone.
    
    - **Canny**: Metode multi-stage termasuk Gaussian blur, gradien, non-maximum suppression, dan hysteresis thresholding. Paling robust terhadap noise, menghasilkan tepi tipis dan akurat. Ideal untuk aplikasi presisi tinggi seperti visi komputer, tetapi lebih kompleks dan lambat.
    
    **Kesimpulan**: Sobel dan Prewitt cocok untuk deteksi tepi cepat; Laplacian untuk analisis derivatif; Canny untuk hasil terbaik dengan noise. Bandingkan visual: Sobel/Prewitt menunjukkan gradien, Laplacian menonjolkan detail halus, Canny memberikan tepi bersih tanpa noise.
    """)
else:
    st.write("Silakan unggah gambar untuk memulai.")
