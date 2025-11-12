import numpy as np
import time
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import pandas as pd

try:
    # 1. Сгенерируем 1 миллион точек
    n_samples = 10000  # 1 миллион
    n_features = 2  # 2D пространство
    n_clusters = 5  # Число кластеров

    # Генерация данных
    X, _ = make_blobs(n_samples=n_samples, centers=n_clusters, n_features=n_features, random_state=42)

    # 2. Применим K-Means
    start_time = time.time()
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans.fit(X)
    kmeans_time = time.time() - start_time

    # Оценка качества кластеризации с помощью Silhouette Score
    kmeans_silhouette = silhouette_score(X, kmeans.labels_)

    # 3. Применим MiniBatchKMeans
    start_time = time.time()
    minibatch_kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, batch_size=10000)
    minibatch_kmeans.fit(X)
    minibatch_kmeans_time = time.time() - start_time

    # Оценка качества кластеризации с помощью Silhouette Score
    minibatch_kmeans_silhouette = silhouette_score(X, minibatch_kmeans.labels_)

    # 4. Сравнение времени выполнения и качества кластеров
    print(f"Время выполнения K-Means: {kmeans_time:.4f} секунд")
    print(f"Silhouette Score для K-Means: {kmeans_silhouette:.4f}")
    print(f"Время выполнения MiniBatchKMeans: {minibatch_kmeans_time:.4f} секунд")
    print(f"Silhouette Score для MiniBatchKMeans: {minibatch_kmeans_silhouette:.4f}")

    # 5. Визуализация кластеров
    plt.figure(figsize=(12, 6))

    # KMeans
    plt.subplot(1, 2, 1)
    plt.scatter(X[:, 0], X[:, 1], c=kmeans.labels_, cmap='viridis', s=1)
    plt.title("K-Means Clustering")

    # MiniBatchKMeans
    plt.subplot(1, 2, 2)
    plt.scatter(X[:, 0], X[:, 1], c=minibatch_kmeans.labels_, cmap='viridis', s=1)
    plt.title("MiniBatchKMeans Clustering")

    plt.tight_layout()
    plt.show()

    # Таблица сравнения
    comparison = {
        'Algorithm': ['K-Means', 'MiniBatchKMeans'],
        'Time (seconds)': [kmeans_time, minibatch_kmeans_time],
        'Silhouette Score': [kmeans_silhouette, minibatch_kmeans_silhouette]
    }

    # Генерация таблицы
    df_comparison = pd.DataFrame(comparison)
    print("Таблица сравнения:")
    print(df_comparison)

except Exception as e:
    print(f"Произошла ошибка: {e}")
