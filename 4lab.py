import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

# 1. Генерация случайных данных (make_blobs)
# Сгенерируем 300 точек в 2D пространстве с 4 кластерами
X, y = make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=0)

# Применим стандартизацию данных (опционально)
scaler = StandardScaler()
X = scaler.fit_transform(X)

# 2. Применение алгоритма k-means

# Применяем k-means с 4 кластерами
kmeans = KMeans(n_clusters=4)
kmeans.fit(X)

# Получаем метки кластеров и центры
y_kmeans = kmeans.predict(X)
centroids = kmeans.cluster_centers_

# 3. Визуализация кластеров и центров

plt.figure(figsize=(8, 6))

# Рисуем данные, разделенные по кластерам
plt.scatter(X[:, 0], X[:, 1], c=y_kmeans, cmap='viridis')

# Рисуем центры кластеров
plt.scatter(centroids[:, 0], centroids[:, 1], s=200, c='red', marker='X', label='Centroids')
plt.title('K-means Clustering with Centroids')
plt.legend()
plt.show()

# 4. Используем метод локтя для выбора числа кластеров

# Мы будем пробовать различные значения k и вычислять инерцию (сумму квадратов расстояний)
inertia = []
k_range = range(1, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k)
    kmeans.fit(X)
    inertia.append(kmeans.inertia_)  # Инерция - это сумма квадратов расстояний

# Визуализируем метод локтя
plt.figure(figsize=(8, 6))
plt.plot(k_range, inertia, marker='o', linestyle='-', color='b')
plt.title('Elbow Method for Optimal k')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.show()
