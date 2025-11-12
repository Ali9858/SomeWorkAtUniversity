import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial.distance import euclidean, cityblock, cosine

# 1. Создание случайных векторов
np.random.seed(42)  # Для воспроизводимости
n = 5  # Размерность векторов
m = 4  # Количество векторов

# Генерируем случайные векторы
vectors = np.random.rand(m, n)

# 2. Рассчитываем метрики расстояния для каждой пары векторов
euclid_dist = np.zeros((m, m))
manhattan_dist = np.zeros((m, m))
cosine_sim = np.zeros((m, m))

# Заполняем матрицы расстояний
for i in range(m):
    for j in range(m):
        euclid_dist[i, j] = euclidean(vectors[i], vectors[j])
        manhattan_dist[i, j] = cityblock(vectors[i], vectors[j])
        cosine_sim[i, j] = cosine(vectors[i], vectors[j])

# 3. Визуализация матрицы расстояний (heatmap)
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Евклидова метрика
sns.heatmap(euclid_dist, annot=True, cmap='Blues', ax=axes[0])
axes[0].set_title('Euclidean Distance')

# Манхэттенская метрика
sns.heatmap(manhattan_dist, annot=True, cmap='Oranges', ax=axes[1])
axes[1].set_title('Manhattan Distance')

# Косинусное сходство (обратите внимание, что 1 - сходство)
sns.heatmap(1 - cosine_sim, annot=True, cmap='Greens', ax=axes[2])
axes[2].set_title('Cosine Similarity')

plt.tight_layout()
plt.show()

# Вывод векторов для справки
print("Сгенерированные векторы:")
print(vectors)

#Сгенерированные векторы:
#[[0.37454012 0.95071431 0.73199394 0.59865848 0.15601864]
# [0.15599452 0.05808361 0.86617615 0.60111501 0.70807258]
# [0.02058449 0.96990985 0.83244264 0.21233911 0.18182497]
# [0.18340451 0.30424224 0.52475643 0.43194502 0.29122914]]

#Матрицы расстояний (выводятся в heatmap):
#- Евклидова дистанция
#- Манхэттенская дистанция
#- Косинусное сходство (1 - сходство)
