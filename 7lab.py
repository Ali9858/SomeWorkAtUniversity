import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN

# 1. Генерация данных (полумесяцы)
n_samples = 1000
X, _ = make_moons(n_samples=n_samples, noise=0.1, random_state=42)

# 2. Функция для визуализации результатов кластеризации
def plot_dbscan(X, db, eps, min_samples):
    plt.figure(figsize=(8, 6))
    core_samples_mask = np.zeros_like(db.labels_, dtype=bool)
    core_samples_mask[db.core_sample_indices_] = True

    # Получаем уникальные метки кластеров
    labels = db.labels_
    
    # Определяем цвета для кластеров
    unique_labels = set(labels)
    colors = [plt.cm.Spectral(float(i) / len(unique_labels)) for i in range(len(unique_labels))]

    # Рисуем все точки
    for k, color in zip(unique_labels, colors):
        class_member_mask = (labels == k)
        xy = X[class_member_mask & core_samples_mask]
        plt.plot(xy[:, 0], xy[:, 1], 'o', markerfacecolor=color, markeredgecolor='k', markersize=6)
        
        # Рисуем шум (метка -1)
        xy = X[class_member_mask & ~core_samples_mask]
        plt.plot(xy[:, 0], xy[:, 1], 'x', markerfacecolor='k', markeredgecolor='k', markersize=6)

    plt.title(f'DBSCAN Clustering (eps={eps}, min_samples={min_samples})')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.show()

# 3. Применение DBSCAN с разными параметрами

# Сначала применим DBSCAN с некоторыми стандартными параметрами
eps_values = [0.1, 0.2, 0.3]  # Разные значения для eps
min_samples_values = [3, 5, 10]  # Разные значения для min_samples

for eps in eps_values:
    for min_samples in min_samples_values:
        print(f"Применение DBSCAN с eps={eps} и min_samples={min_samples}")
        
        # Применяем DBSCAN
        db = DBSCAN(eps=eps, min_samples=min_samples)
        db.fit(X)

        # Визуализируем результат
        plot_dbscan(X, db, eps, min_samples)
