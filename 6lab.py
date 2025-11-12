import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.datasets import make_blobs

# 1. Сгенерируем случайные данные (1000 точек, 5 кластеров)
n_samples = 1000
n_features = 2
n_clusters = 5

X, _ = make_blobs(n_samples=n_samples, centers=n_clusters, n_features=n_features, random_state=42)

# 2. Применим иерархическую кластеризацию методом Ward
Z = linkage(X, method='ward')

# 3. Построим дендрограмму
plt.figure(figsize=(10, 7))
dendrogram(Z)
plt.title('Dendrogram (Hierarchical Clustering)')
plt.xlabel('Sample index')
plt.ylabel('Distance')
plt.show()

# 4. Определим оптимальное число кластеров с помощью дендрограммы
# Для этого обрезаем дендрограмму, установив порог на расстоянии
max_d = 150  # Выберите порог, это будет ваше максимальное расстояние
clusters = fcluster(Z, max_d, criterion='distance')

# 5. Визуализация кластеров
plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1], c=clusters, cmap='viridis', s=20)
plt.title("Clusters after Hierarchical Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()

# 6. Выводим информацию о числе кластеров
print(f"Количество кластеров: {len(np.unique(clusters))}")
