import os
import cv2
import numpy as np


def load_images_from_folder(base_dir, target_size=(128, 128), limit_per_class=None):
    """
    Membaca seluruh foto dari subfolder 'REAL' dan 'FAKE',
    mengubahnya ke hitam-putih (grayscale), dan menyeragamkan ukurannya.
    """
    images = []
    labels = []
    class_map = {'REAL': 0, 'FAKE': 1}

    for class_name, label in class_map.items():
        folder_path = os.path.join(base_dir, class_name)
        if not os.path.exists(folder_path):
            raise FileNotFoundError(f"Folder tidak ditemukan: {folder_path}")

        filenames = os.listdir(folder_path)
        if limit_per_class is not None:
            filenames = filenames[:limit_per_class]

        for fname in filenames:
            file_path = os.path.join(folder_path, fname)
            img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            img_resized = cv2.resize(
                img, target_size, interpolation=cv2.INTER_AREA
            )
            images.append(img_resized)
            labels.append(label)

    return np.array(images), np.array(labels)


def load_single_image(image_path, target_size=(128, 128)):
    """
    Membaca dan merapikan 1 foto baru (tes_baru.png) untuk demo presentasi.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Foto gagal dibaca, cek kembali lokasinya: {image_path}")

    return cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)


if __name__ == "__main__":
    X_train_img, y_train = load_images_from_folder(
        "dataset/train", target_size=(128, 128)
    )
    X_test_img, y_test = load_images_from_folder(
        "dataset/test", target_size=(128, 128)
    )
    demo_img = load_single_image("TesBaru_003979.jpg", target_size=(128, 128))

    print("=== HASIL PENGECEKAN DATASET ===")
    print(f"Jumlah & ukuran foto Train : {X_train_img.shape}")
    print(f"Jumlah label Train         : {y_train.shape}")
    print(f"Jumlah & ukuran foto Test  : {X_test_img.shape}")
    print(f"Jumlah label Test          : {y_test.shape}")
    print(f"Ukuran foto demo           : {demo_img.shape}")