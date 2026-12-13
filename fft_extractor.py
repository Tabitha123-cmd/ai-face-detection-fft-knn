import cv2
import numpy as np
from scipy.interpolate import griddata
import radialProfile

# Sesuaikan nama import di bawah ini dengan nama fungsi yang dibuat Chimken di data_loader.py
# Contoh jika fungsi Chimken mengembalikan array gambar grayscale (X_train_img, y_train):
import data_loader 

N = 88
epsilon = 1e-8

def extract_single_fft(img_gray):
    """
    Mengubah 1 gambar grayscale (2D) menjadi vektor fitur frekuensi 1D (88 angka)
    menggunakan 2D-FFT dan Azimuthal Average (radialProfile).
    """
    # 1. Transformasi 2D-FFT & geser frekuensi rendah ke tengah
    f = np.fft.fft2(img_gray)
    fshift = np.fft.fftshift(f)
    fshift += epsilon
    
    # 2. Hitung Log Magnitude Spectrum
    magnitude_spectrum = 20 * np.log(np.abs(fshift))
    
    # 3. Ringkas spektrum 2D menjadi profil radial 1D
    psd1D = radialProfile.azimuthalAverage(magnitude_spectrum)
    
    # 4. Interpolasi agar panjang vektor selalu seragam (N = 88 fitur)
    points = np.linspace(0, N, num=psd1D.size)
    xi = np.linspace(0, N, num=N)
    interpolated = griddata(points, psd1D, xi, method='cubic')
    
    return interpolated

def extract_batch_fft(images_array):
    """
    Memproses ratusan/ribuan gambar sekaligus menjadi matriks fitur 2D (jumlah_foto x 88).
    """
    features = []
    for img in images_array:
        feat = extract_single_fft(img)
        features.append(feat)
    return np.array(features)

def normalize_features(X_train, X_test):
    """
    Normalisasi Z-Score menggunakan mean dan std dari data Training
    agar skala angka seragam sebelum dihitung jaraknya oleh K-NN.
    """
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0) + 1e-8
    X_train_norm = (X_train - mean) / std
    X_test_norm = (X_test - mean) / std
    return X_train_norm, X_test_norm, mean, std

# --- BAGIAN TES MANDIRI ORANG 2 ---
if __name__ == "__main__":
    # Pastikan path folder sesuai milik Chimken: "Training" dan "Testing"
    # (Sesuaikan pemanggilan fungsi di bawah ini dengan isi data_loader.py Chimken)
    X_train_img, y_train = data_loader.load_images_from_folder(
        "dataset/train", target_size=(128, 128)
    )
    X_test_img, y_test = data_loader.load_images_from_folder(
        "dataset/test", target_size=(128, 128)
    )

    print("Sedang mengekstrak fitur 2D-FFT...")
    X_train_fft = extract_batch_fft(X_train_img)
    X_test_fft = extract_batch_fft(X_test_img)

    X_train_norm, X_test_norm, mean, std = normalize_features(X_train_fft, X_test_fft)

    print("=== HASIL EKSTRAKSI FFT BERHASIL ===")
    print("Dimensi X_train siap untuk K-NN:", X_train_norm.shape) # Harusnya (jumlah_train, 88)
    print("Dimensi X_test siap untuk K-NN :", X_test_norm.shape)  # Harusnya (jumlah_test, 88)