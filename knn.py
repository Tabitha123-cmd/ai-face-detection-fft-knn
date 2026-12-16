import numpy as np
from collections import Counter


def compute_distances(X_train, X_test, metric='euclidean'):
    X_train = np.atleast_2d(np.asarray(X_train, dtype=np.float64))
    X_test = np.atleast_2d(np.asarray(X_test, dtype=np.float64))

    if X_train.shape[0] == 0:
        raise ValueError("X_train tidak boleh kosong.")
    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError(
            f"Jumlah fitur X_train ({X_train.shape[1]}) dan X_test ({X_test.shape[1]}) tidak sama."
        )

    if metric == 'euclidean':
        # Rumus cepat Euclidean: sqrt(||a||^2 + ||b||^2 - 2 a.b^T)
        train_sq = np.sum(X_train ** 2, axis=1)
        test_sq = np.sum(X_test ** 2, axis=1)[:, np.newaxis]
        cross_term = np.dot(X_test, X_train.T)
        dists = np.sqrt(np.maximum(test_sq + train_sq - 2 * cross_term, 0))
    elif metric == 'manhattan':
        # Hitung per baris uji agar tidak memakan RAM besar (3D broadcast)
        dists = np.empty((X_test.shape[0], X_train.shape[0]), dtype=np.float64)
        for i, x in enumerate(X_test):
            dists[i] = np.sum(np.abs(X_train - x), axis=1)
    else:
        raise ValueError("Metrik harus 'euclidean' atau 'manhattan'")
    return dists


def predict_knn(X_train, y_train, X_test, k=5, metric='euclidean'):
    X_train = np.atleast_2d(np.asarray(X_train, dtype=np.float64))
    y_train = np.asarray(y_train)
    X_test_arr = np.asarray(X_test, dtype=np.float64)

    if X_train.shape[0] == 0:
        raise ValueError("X_train tidak boleh kosong.")
    if y_train.shape[0] != X_train.shape[0]:
        raise ValueError(
            f"Jumlah sampel X_train ({X_train.shape[0]}) dan y_train ({y_train.shape[0]}) tidak sama."
        )
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1 or k > X_train.shape[0]:
        raise ValueError(f"Nilai k harus antara 1 dan {X_train.shape[0]}, diterima: {k}")

    if X_test_arr.size == 0 and X_test_arr.ndim == 2:
        if X_test_arr.shape[1] != X_train.shape[1]:
            raise ValueError(
                f"Jumlah fitur X_train ({X_train.shape[1]}) dan X_test ({X_test_arr.shape[1]}) tidak sama."
            )
        return np.empty(0, dtype=y_train.dtype)
    X_test = np.atleast_2d(X_test_arr)

    dists = compute_distances(X_train, X_test, metric=metric)
    num_test = X_test.shape[0]
    y_pred = np.empty(num_test, dtype=y_train.dtype)

    for i in range(num_test):
        # Ambil k tetangga terdekat dengan O(N), lalu urutkan dari yang paling dekat
        top_k = np.argpartition(dists[i], k - 1)[:k]
        closest_idx = top_k[np.argsort(dists[i, top_k])]
        closest_labels = y_train[closest_idx]

        # Voting kelas mayoritas
        most_common = Counter(closest_labels).most_common(1)[0][0]
        y_pred[i] = most_common

    return y_pred

