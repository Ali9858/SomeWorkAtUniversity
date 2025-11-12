import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, StandardScaler

data = pd.read_csv(r'C:\Users\Алибек\Desktop\лабораторные Обнаружение знаний и интеллектуальный анализ данных\1 лаб\Iris.csv', sep=',')

# Убедимся, что столбцы не содержат лишних пробелов
data.columns = data.columns.str.strip()

# Проверим названия столбцов
print("Столбцы в наборе данных:", data.columns)

# 2. Преобразование категориального признака 'Species' в числовой
# Преобразуем категориальный признак 'Species' в бинарные признаки
if 'Species' in data.columns:
    data = pd.get_dummies(data, columns=['Species'], drop_first=True)  # drop_first=True для избегания мультиколлинеарности
else:
    print("Столбец 'Species' не найден.")

# Проверим результат преобразования
print(data.head())

# 3. Визуализация распределений признаков

# Гистограммы для числовых признаков
data[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']].hist(bins=20, figsize=(10,8))
plt.tight_layout()
plt.show()

# График рассеяния для пары признаков
plt.figure(figsize=(8,6))
plt.scatter(data['SepalLengthCm'], data['SepalWidthCm'], c='blue', label='Sepal')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Sepal Width (cm)')
plt.title('Sepal Length vs Sepal Width')
plt.show()

# Графики Boxplot для признаков
plt.figure(figsize=(12,8))

plt.subplot(2, 2, 1)
plt.boxplot(data['SepalLengthCm'])
plt.title('Sepal Length')

plt.subplot(2, 2, 2)
plt.boxplot(data['SepalWidthCm'])
plt.title('Sepal Width')

plt.subplot(2, 2, 3)
plt.boxplot(data['PetalLengthCm'])
plt.title('Petal Length')

plt.subplot(2, 2, 4)
plt.boxplot(data['PetalWidthCm'])
plt.title('Petal Width')

plt.tight_layout()
plt.show()

# 4. Сохранение оригинальных данных до нормализации и стандартизации

# Создадим копии данных для нормализации и стандартизации
data_normalized = data.copy()
data_standardized = data.copy()

# 5. Нормализация данных
scaler = MinMaxScaler()
data_normalized[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']] = scaler.fit_transform(
    data_normalized[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']])

# 6. Стандартизация данных
scaler_standard = StandardScaler()
data_standardized[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']] = scaler_standard.fit_transform(
    data_standardized[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']])

# 7. Сравнение результатов нормализации и стандартизации

# Гистограммы после нормализации и стандартизации
fig, axs = plt.subplots(1, 2, figsize=(14,6))

# Нормализованные данные
data_normalized[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']].hist(bins=20, ax=axs[0], color='lightblue', edgecolor='black')
axs[0].set_title('Normalized Data')

# Стандартизированные данные
data_standardized[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']].hist(bins=20, ax=axs[1], color='lightgreen', edgecolor='black')
axs[1].set_title('Standardized Data')

plt.tight_layout()
plt.show()

