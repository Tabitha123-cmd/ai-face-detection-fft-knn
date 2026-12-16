import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
import data_loader
import fft_extractor
import knn


def main():
    print("1. Memuat dataset gambar...")
    X_train_img, y_train = data_loader.load_images_from_folder("dataset/train", target_size=(128, 128))
    X_test_img, y_test = data_loader.load_images_from_folder("dataset/test", target_size=(128, 128))
    print(f"   Train: {X_train_img.shape[0]} gambar | Test: {X_test_img.shape[0]} gambar")

    print("\n2. Mengekstrak fitur 2D-FFT dan Radial Profile...")
    X_train_fft = fft_extractor.extract_batch_fft(X_train_img)
    X_test_fft = fft_extractor.extract_batch_fft(X_test_img)
    X_train_norm, X_test_norm, mean, std = fft_extractor.normalize_features(X_train_fft, X_test_fft)

    print("\n3. Menjalankan Hyperparameter Tuning K-NN...")
    k_values = [1, 3, 5, 7, 9, 11]
    metrics = ['euclidean', 'manhattan']
    results = []

    best_acc = -1
    best_params = {}
    best_preds = None

    for metric in metrics:
        for k in k_values:
            y_pred = knn.predict_knn(X_train_norm, y_train, X_test_norm, k=k, metric=metric)
            acc = np.mean(y_pred == y_test) * 100
            results.append({
                'Metrik Jarak': metric.capitalize(),
                'Nilai k': k,
                'Akurasi (%)': round(acc, 2)
            })

            if acc > best_acc:
                best_acc = acc
                best_params = {'metric': metric, 'k': k}
                best_preds = y_pred

    df_results = pd.DataFrame(results)
    print("\n=== TABEL HASIL TUNING K-NN ===")
    print(df_results.to_string(index=False))
    print(f"\nKonfigurasi Terbaik: k = {best_params['k']}, Metrik = {best_params['metric']} (Akurasi: {best_acc:.2f}%)")

    print("\n=== CLASSIFICATION REPORT MODEL TERBAIK ===")
    print(
        classification_report(
            y_test,
            best_preds,
            labels=[0, 1],
            target_names=['REAL (0)', 'FAKE / AI (1)'],
            zero_division=0,
        )
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Grafik Kiri: Confusion Matrix
    cm = confusion_matrix(y_test, best_preds, labels=[0, 1])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['REAL', 'FAKE (AI)'])
    disp.plot(ax=axes[0], cmap='Blues', colorbar=False)
    axes[0].set_title(f"Confusion Matrix (k={best_params['k']}, {best_params['metric']})")

    # Grafik Kanan: Kurva Tuning Nilai k
    for metric in metrics:
        subset = df_results[df_results['Metrik Jarak'] == metric.capitalize()]
        axes[1].plot(subset['Nilai k'], subset['Akurasi (%)'], marker='o', label=metric.capitalize())

    axes[1].set_title("Pengaruh Nilai k terhadap Akurasi")
    axes[1].set_xlabel("Nilai k (Jumlah Tetangga Terdekat)")
    axes[1].set_ylabel("Akurasi (%)")
    axes[1].set_xticks(k_values)
    axes[1].grid(True, linestyle='--', alpha=0.6)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("hasil_evaluasi_knn.png", dpi=300)
    plt.close(fig)
    print("Grafik evaluasi disimpan sebagai 'hasil_evaluasi_knn.png'.")

    # 5. Uji Demo
    demo_path = "TesBaru_003979.jpg"
    if os.path.exists(demo_path):
        print(f"\n4. Menguji foto demo '{demo_path}'...")
        demo_img = data_loader.load_single_image(demo_path, target_size=(128, 128))
        demo_fft = fft_extractor.extract_single_fft(demo_img)
        demo_norm = ((demo_fft - mean) / std).reshape(1, -1)

        pred_label = knn.predict_knn(
            X_train_norm,
            y_train,
            demo_norm,
            k=best_params['k'],
            metric=best_params['metric'],
        )[0]
        hasil_teks = "FAKE / BUATAN AI (1)" if pred_label == 1 else "REAL / ASLI (0)"
        print(f"   Hasil Prediksi Model: {hasil_teks}")


if __name__ == "__main__":
    main()


