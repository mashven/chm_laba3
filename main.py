import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
from sklearn.datasets import load_iris

rng = np.random.default_rng(67)

print("Все библиотеки подключены!")
iris = load_iris(as_frame=True)
print(iris.data.head())

A = rng.normal(loc=0, scale=1, size=1000)
print("Выборка A:")
print("Первые 10 значений:", A[:10])
print("Количество элементов:", len(A))
print("Среднее:", A.mean())
print("Стандартное отклонение:", A.std())

B = rng.uniform(low=-3, high=3, size=1000)

print("\nВыборка B:")
print("Первые 10 значений:", B[:10])
print("Количество элементов:", len(B))
print("Минимум:", B.min())
print("Максимум:", B.max())
print("Среднее:", B.mean())

C1 = rng.normal(loc=-2, scale=0.5, size=500)
C2 = rng.normal(loc=2, scale=0.5, size=500)

C = np.concatenate((C1, C2))

rng.shuffle(C)

print("\nВыборка C:")
print("Первые 10 значений:", C[:10])
print("Количество элементов:", len(C))
print("Минимум:", C.min())
print("Максимум:", C.max())
print("Среднее:", C.mean())
print("Стандартное отклонение:", C.std())

data = pd.DataFrame({
    "A": pd.Series(A),
    "B": pd.Series(B),
    "C": pd.Series(C)
})

data.to_csv("samples.csv", index=False)

print("\nВыборки сохранены в файл samples.csv")

iris = load_iris(as_frame=True)

df = iris.frame

print("\nПервые 5 строк Iris:")
print(df.head())

df = df.rename(columns={
    "sepal length (cm)": "sepal_length",
    "sepal width (cm)": "sepal_width",
    "petal length (cm)": "petal_length",
    "petal width (cm)": "petal_width",
    "target": "species"
})

df["species"] = df["species"].map({
    0: "setosa",
    1: "versicolor",
    2: "virginica"
})

print("\nПервые 5 строк после обработки:")
print(df.head())

print("\nРазмер таблицы:")
print(df.shape)

print("\nТипы данных:")
print(df.dtypes)

print("\nКоличество пропусков:")
print(df.isnull().sum())

print("\nКоличество представителей каждого вида:")
print(df["species"].value_counts())

print("\nКоличество уникальных видов:")
print(df["species"].nunique())

# Статистические характеристики выборок A, B и C

samples = {
    "A": A,
    "B": B,
    "C": C
}

for name, sample in samples.items():
    print(f"\nСтатистические характеристики выборки {name}:")

    print("Количество:", len(sample))
    print("Минимум:", sample.min())
    print("Максимум:", sample.max())
    print("Среднее:", sample.mean())
    print("Медиана:", np.median(sample))
    print("Стандартное отклонение:", sample.std())

    q25 = np.quantile(sample, 0.25)
    q75 = np.quantile(sample, 0.75)

    print("Q0.25:", q25)
    print("Q0.75:", q75)
    print("Размах:", sample.max() - sample.min())
    print("IQR:", q75 - q25)

# Сортировка выборки A
A_sorted = np.sort(A)

print("\nПервые 5 значений отсортированной A:")
print(A_sorted[:5])

print("\nПоследние 5 значений отсортированной A:")
print(A_sorted[-5:])

# Поиск выборки с максимальным стандартным отклонением
std_values = {
    name: sample.std()
    for name, sample in samples.items()
}

max_std_sample = max(std_values, key=std_values.get)

print("\nВыборка с максимальным стандартным отклонением:")
print(max_std_sample, std_values[max_std_sample])

# Статистические характеристики числовых признаков Iris

numeric_columns = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width"
]

print("\nСтатистические характеристики Iris:")
print(df[numeric_columns].describe())

iris_stats = df[numeric_columns].describe().T

iris_stats["range"] = (
    iris_stats["max"] - iris_stats["min"]
)

iris_stats["IQR"] = (
    iris_stats["75%"] - iris_stats["25%"]
)

print("\nПолная таблица статистических характеристик Iris:")
print(iris_stats)
print("\nДлина лепестка по видам:")
print(
    df.groupby("species")["petal_length"].describe()
)

# Межквартильный размах petal_length по видам

species_iqr = (
    df.groupby("species")["petal_length"]
    .quantile(0.75)
    -
    df.groupby("species")["petal_length"]
    .quantile(0.25)
)

print("\nIQR длины лепестка по видам:")
print(species_iqr)

# Объединяем все три выборки
all_values = np.concatenate((A, B, C))

# Создаём 20 одинаковых интервалов
common_bins = np.linspace(
    all_values.min(),
    all_values.max(),
    21
)
# Создаём область с тремя графиками
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Названия выборок
samples = {"A": A, "B": B, "C": C}

# Строим гистограммы
for ax, (name, sample) in zip(axes, samples.items()):

    # Гистограмма
    ax.hist(sample, bins=common_bins, edgecolor="black")

    # Линия среднего
    ax.axvline(
        sample.mean(),
        color="red",
        linestyle="--",
        label="Среднее"
    )

    # Линия медианы
    ax.axvline(
        np.median(sample),
        color="green",
        linestyle="-",
        label="Медиана"
    )

    # Название и подписи
    ax.set_title(f"Выборка {name}")
    ax.set_xlabel("Значение")
    ax.set_ylabel("Частота")
    ax.legend()

# Общий заголовок
fig.suptitle("Гистограммы выборок A, B и C")

# Настраиваем расположение графиков
fig.tight_layout()

# Сохраняем изображение
fig.savefig("histograms_ABC.png", dpi=300)

# Показываем графики
plt.show()

# Количество интервалов
bins_list = [5, 15, 40]

# Создаём три графика
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, bins in zip(axes, bins_list):
    ax.hist(C, bins=bins, edgecolor="black")

    ax.set_title(f"Количество интервалов: {bins}")
    ax.set_xlabel("Значение")
    ax.set_ylabel("Частота")

fig.suptitle("Влияние количества интервалов на гистограмму C")
fig.tight_layout()

fig.savefig("histograms_C_bins.png", dpi=300)

plt.show()

# Подсчитываем количество объектов каждого вида
species_counts = df["species"].value_counts()

print("\nКоличество объектов каждого вида:")
print(species_counts)

# Рассчитываем долю каждого вида в процентах
species_percent = species_counts / len(df) * 100

# Создаём график
fig, ax = plt.subplots(figsize=(8, 5))

# Строим столбчатую диаграмму
bars = ax.bar(
    species_counts.index,
    species_counts.values,
    edgecolor="black"
)

# Добавляем подписи над столбцами
for bar, percent in zip(bars, species_percent):
    height = bar.get_height()

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{int(height)} ({percent:.1f}%)",
        ha="center",
        va="bottom"
    )

ax.set_title("Количество экземпляров каждого вида Iris")
ax.set_xlabel("Вид ириса")
ax.set_ylabel("Количество экземпляров")

fig.tight_layout()
fig.savefig("iris_species_counts.png", dpi=300)

plt.show()

# Создаём график
fig, ax = plt.subplots(figsize=(9, 6))

# Строим boxplot
df.boxplot(
    column="petal_length",
    by="species",
    ax=ax
)

ax.set_title("Распределение длины лепестков по видам Iris")
ax.set_xlabel("Вид ириса")
ax.set_ylabel("Длина лепестка (см)")

# Убираем дополнительный заголовок Pandas
fig.suptitle("")

fig.tight_layout()
fig.savefig("iris_petal_boxplot.png", dpi=300)

plt.show()

# Boxplot с помощью Plotly

fig = px.box(
    df,
    x="species",
    y="petal_length",
    color="species",
    points="outliers",
    title="Распределение длины лепестков по видам Iris",
    labels={
        "species": "Вид ириса",
        "petal_length": "Длина лепестка (см)"
    }
)

fig.write_html("iris_petal_boxplot_plotly.html")

fig.show()

# ==========================================
# ГРАФИК 5. SCATTER PLOT — MATPLOTLIB
# ==========================================

fig, ax = plt.subplots(figsize=(9, 6))

# Строим отдельную группу точек для каждого вида
for species in df["species"].unique():

    species_data = df[df["species"] == species]

    ax.scatter(
        species_data["petal_length"],
        species_data["petal_width"],
        label=species,
        alpha=0.7
    )

# Название и подписи осей
ax.set_title("Связь длины и ширины лепестков Iris")
ax.set_xlabel("Длина лепестка (см)")
ax.set_ylabel("Ширина лепестка (см)")

# Легенда
ax.legend(title="Вид ириса")

# Сетка
ax.grid(alpha=0.3)

fig.tight_layout()

# Сохраняем график
fig.savefig("iris_scatter_matplotlib.png", dpi=300)

plt.show()

# ==========================================
# ГРАФИК 5. SCATTER PLOT — PLOTLY
# ==========================================

fig = px.scatter(
    df,
    x="petal_length",
    y="petal_width",
    color="species",
    title="Связь длины и ширины лепестков Iris",
    labels={
        "petal_length": "Длина лепестка (см)",
        "petal_width": "Ширина лепестка (см)",
        "species": "Вид ириса"
    },
    opacity=0.7
)

# Добавляем сетку
fig.update_layout(
    xaxis=dict(showgrid=True),
    yaxis=dict(showgrid=True)
)

# Сохраняем интерактивный график
fig.write_html("iris_scatter_plotly.html")

fig.show()

# ==========================================
# ГРАФИК 6. КОРРЕЛЯЦИОННАЯ МАТРИЦА
# ==========================================

# Выбираем только числовые признаки
numeric_columns = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width"
]

# Рассчитываем корреляционную матрицу Пирсона
correlation_matrix = df[numeric_columns].corr(method="pearson")

print("\nКорреляционная матрица:")
print(correlation_matrix.round(2))

# Создаём область графика
fig, ax = plt.subplots(figsize=(8, 6))

# Строим тепловую карту
image = ax.imshow(
    correlation_matrix,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

# Подписываем оси
ax.set_xticks(range(len(numeric_columns)))
ax.set_yticks(range(len(numeric_columns)))

ax.set_xticklabels(numeric_columns, rotation=45, ha="right")
ax.set_yticklabels(numeric_columns)

# Добавляем значения корреляции в ячейки
for i in range(len(numeric_columns)):
    for j in range(len(numeric_columns)):

        ax.text(
            j,
            i,
            f"{correlation_matrix.iloc[i, j]:.2f}",
            ha="center",
            va="center",
            color="black"
        )

# Добавляем цветовую шкалу
fig.colorbar(
    image,
    ax=ax,
    label="Коэффициент корреляции"
)

ax.set_title("Корреляционная матрица признаков Iris")

fig.tight_layout()

# Сохраняем PNG
fig.savefig("iris_correlation_matrix.png", dpi=300)

plt.show()
# Убираем главную диагональ и повторяющиеся пары
correlation_values = correlation_matrix.where(
    np.triu(
        np.ones(correlation_matrix.shape),
        k=1
    ).astype(bool)
)

# Находим пару с максимальной абсолютной корреляцией
strongest_pair = correlation_values.abs().stack().idxmax()

# Получаем коэффициент корреляции
strongest_correlation = correlation_matrix.loc[
    strongest_pair[0],
    strongest_pair[1]
]

print("\nСамая сильная корреляционная связь:")
print(f"Признаки: {strongest_pair[0]} и {strongest_pair[1]}")
print(f"Коэффициент корреляции: {strongest_correlation:.4f}")


# ==========================================
# 8. ЭМПИРИЧЕСКАЯ ФУНКЦИЯ РАСПРЕДЕЛЕНИЯ (ECDF)
# ==========================================

# Функция для расчёта координат ECDF
def calculate_ecdf(sample):
    # Сортируем значения и считаем частоты повторений
    values, counts = np.unique(sample, return_counts=True)

    # Рассчитываем накопленные доли
    cumulative = np.cumsum(counts) / len(sample)

    # Добавляем начальную точку с нулевой накопленной долей
    x = np.concatenate(([values[0]], values))
    y = np.concatenate(([0], cumulative))

    return x, y


# ==========================================
# 8(a). ECDF ДЛЯ СИНТЕТИЧЕСКИХ ВЫБОРОК
# ==========================================

fig, ax = plt.subplots(figsize=(10, 6))

# Выборки A, B и C
samples = {
    "A": A,
    "B": B,
    "C": C
}

# Строим ECDF для каждой выборки
for name, sample in samples.items():

    x, y = calculate_ecdf(sample)

    ax.step(
        x,
        y,
        where="post",
        label=f"Выборка {name}"
    )

    # Отмечаем медиану вертикальной линией
    median = np.median(sample)

    ax.axvline(
        median,
        linestyle="--",
        alpha=0.7,
        label=f"Медиана {name}: {median:.3f}"
    )

# Горизонтальная линия уровня 0.5
ax.axhline(
    0.5,
    color="black",
    linestyle=":",
    label="Уровень 0.5"
)

ax.set_title("Эмпирические функции распределения выборок A, B и C")
ax.set_xlabel("Значение признака")
ax.set_ylabel("Накопленная доля наблюдений")

ax.set_ylim(0, 1.02)
ax.grid(alpha=0.3)
ax.legend()

fig.tight_layout()
fig.savefig("ecdf_samples_ABC.png", dpi=300)

plt.show()


# ==========================================
# 8(b). ECDF ДЛЯ ВИДОВ IRIS
# ==========================================

fig, ax = plt.subplots(figsize=(10, 6))

# Строим отдельную ECDF для каждого вида
for species in df["species"].unique():

    species_data = df[
        df["species"] == species
    ]["petal_length"].to_numpy()

    x, y = calculate_ecdf(species_data)

    ax.step(
        x,
        y,
        where="post",
        label=f"{species}"
    )

    # Отмечаем медиану данного вида
    median = np.median(species_data)

    ax.axvline(
        median,
        linestyle="--",
        alpha=0.7,
        label=f"Медиана {species}: {median:.2f} см"
    )

# Уровень накопленной доли 0.5
ax.axhline(
    0.5,
    color="black",
    linestyle=":",
    label="Уровень 0.5"
)

ax.set_title("ECDF длины лепестков по видам Iris")
ax.set_xlabel("Длина лепестка (см)")
ax.set_ylabel("Накопленная доля наблюдений")

ax.set_ylim(0, 1.02)
ax.grid(alpha=0.3)
ax.legend()

fig.tight_layout()
fig.savefig("ecdf_iris_species.png", dpi=300)

plt.show()


# ==========================================
# 8(c). ДОЛЯ ЛЕПЕСТКОВ ДЛИНОЙ НЕ БОЛЕЕ 4 СМ
# ==========================================

print("\nДоля растений с длиной лепестка не более 4 см:")

for species in df["species"].unique():

    species_data = df[
        df["species"] == species
    ]["petal_length"]

    # Считаем количество подходящих наблюдений
    count = (species_data <= 4).sum()

    # Рассчитываем долю
    proportion = count / len(species_data)

    print(
        f"{species}: "
        f"{count} из {len(species_data)}, "
        f"доля = {proportion:.2f} "
        f"({proportion * 100:.1f}%)"
    )


# ==========================================
# 8(d). ВЫВОД МЕДИАН
# ==========================================

print("\nМедианы длины лепестков по видам:")

for species in df["species"].unique():

    species_data = df[
        df["species"] == species
    ]["petal_length"]

    print(
        f"{species}: "
        f"{species_data.median():.2f} см"
    )


print("\nМедианы синтетических выборок:")

for name, sample in samples.items():
    print(
        f"{name}: "
        f"{np.median(sample):.4f}"
    )


# ==========================================
# 5. УСТОЙЧИВОСТЬ СРЕДНЕГО И МЕДИАНЫ
# ==========================================

# Выбираем вид ирисов
selected_species = "virginica"

# Получаем значения длины лепестков выбранного вида
original_sample = df[
    df["species"] == selected_species
]["petal_length"].to_numpy()

# Количество наблюдений
n = len(original_sample)

# Рассчитываем среднее и медиану исходной выборки
original_mean = np.mean(original_sample)
original_median = np.median(original_sample)

print("\nБутстреп-анализ для вида:", selected_species)
print("Количество наблюдений:", n)
print(f"Среднее исходной выборки: {original_mean:.4f}")
print(f"Медиана исходной выборки: {original_median:.4f}")


# ==========================================
# 5.2. ФОРМИРОВАНИЕ БУТСТРЕП-ВЫБОРОК
# ==========================================

# Фиксируем начальное состояние генератора
rng_bootstrap = np.random.default_rng(42)

# Количество бутстреп-выборок
n_bootstrap = 1000

# Списки для хранения результатов
bootstrap_means = []
bootstrap_medians = []

# Формируем 1000 бутстреп-выборок
for i in range(n_bootstrap):

    # Выбираем 50 наблюдений с возвращением
    bootstrap_sample = rng_bootstrap.choice(
        original_sample,
        size=n,
        replace=True
    )

    # Рассчитываем среднее и медиану
    bootstrap_means.append(np.mean(bootstrap_sample))
    bootstrap_medians.append(np.median(bootstrap_sample))

# Создаём отдельную таблицу с результатами
bootstrap_results = pd.DataFrame({
    "mean": bootstrap_means,
    "median": bootstrap_medians
})

# Сохраняем таблицу в CSV
bootstrap_results.to_csv("bootstrap_results.csv", index=False)

print("\nПервые 5 строк бутстреп-таблицы:")
print(bootstrap_results.head())

print("\nРазмер бутстреп-таблицы:")
print(bootstrap_results.shape)


# ==========================================
# 5.3. ГИСТОГРАММЫ БУТСТРЕП-РАСПРЕДЕЛЕНИЙ
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Гистограмма бутстреп-средних
axes[0].hist(
    bootstrap_results["mean"],
    bins=25,
    edgecolor="black",
    alpha=0.7
)

axes[0].axvline(
    original_mean,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Исходное среднее: {original_mean:.3f}"
)

axes[0].set_title("Бутстреп-распределение среднего")
axes[0].set_xlabel("Среднее значение длины лепестка (см)")
axes[0].set_ylabel("Частота")
axes[0].legend()
axes[0].grid(alpha=0.3)


# Гистограмма бутстреп-медиан
axes[1].hist(
    bootstrap_results["median"],
    bins=25,
    edgecolor="black",
    alpha=0.7
)

axes[1].axvline(
    original_median,
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Исходная медиана: {original_median:.3f}"
)

axes[1].set_title("Бутстреп-распределение медианы")
axes[1].set_xlabel("Медиана длины лепестка (см)")
axes[1].set_ylabel("Частота")
axes[1].legend()
axes[1].grid(alpha=0.3)

fig.suptitle(
    "Сравнение устойчивости среднего и медианы для Iris Virginica"
)

fig.tight_layout()
fig.savefig("bootstrap_histograms.png", dpi=300)
plt.show()


# ==========================================
# 5.4. СРАВНЕНИЕ УСТОЙЧИВОСТИ
# ==========================================

# Рассчитываем стандартное отклонение бутстреп-результатов
std_mean = bootstrap_results["mean"].std()
std_median = bootstrap_results["median"].std()

# Рассчитываем средние значения бутстреп-распределений
bootstrap_mean_avg = bootstrap_results["mean"].mean()
bootstrap_median_avg = bootstrap_results["median"].mean()

print("\nСравнение устойчивости среднего и медианы:")

print(f"Среднее бутстреп-средних: {bootstrap_mean_avg:.4f}")
print(f"Стандартное отклонение средних: {std_mean:.4f}")

print(f"Среднее бутстреп-медиан: {bootstrap_median_avg:.4f}")
print(f"Стандартное отклонение медиан: {std_median:.4f}")

if std_mean > std_median:
    print("Среднее сильнее изменяется при повторной выборке.")
elif std_mean < std_median:
    print("Медиана сильнее изменяется при повторной выборке.")
else:
    print("Среднее и медиана изменяются одинаково.")
