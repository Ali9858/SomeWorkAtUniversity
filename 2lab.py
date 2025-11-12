import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Загрузка данных
data = pd.read_csv('Iris.csv')

# Убедимся, что столбцы не содержат лишних пробелов
data.columns = data.columns.str.strip()

# Проверим названия столбцов
print("Столбцы в наборе данных:", data.columns)

# Преобразуем категориальный признак 'Species' в числовой (если столбец существует)
if 'Species' in data.columns:
    data = pd.get_dummies(data, columns=['Species'], drop_first=True)  # Преобразуем в бинарные признаки
else:
    print("Столбец 'Species' не найден.")

# Проверим результат преобразования
print(data.head())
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
