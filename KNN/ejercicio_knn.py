#KNN o K vecinos mas cercanos es un algoritmo de aprendizaje automatico (machine learning)
#que sirve principalmente para clasificar un dato nuevo o estimar un valor numerico 
#comparandolo con los ejemplos mas parecidos que ya conoce.
#En lugar de aprender una fórmula general como hace una regresión o una red neuronal,
#KNN guarda los datos de entrenamiento y decide mirando que tiene cerca cada dato nuevo.

import time# para medir cuanto tiempo tarda en ejecutarse un bloque de código
import numpy as np#con el alias np para trabajar con arreglos numericos, matrices y operaciones rapidas con los datos
from sklearn.datasets import make_classification#nos ayuda a generar un dataset sintetico de clasificacion con la cantidad de filas, columnas y clases que nosotros le indiquemos
from sklearn.model_selection import train_test_split#divide los datos en dos grupos: uno para entrenar el modelo y otro para pobrar que tanto acierta los datos
from sklearn.preprocessing import StandardScaler#para estandarizar las columnas numericas
from sklearn.neighbors import KNeighborsClassifier#algoritmo KNN
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix#importa 3 funciones para evaluar que tan buena es la prediccion del modelo

#Dataset con 12,000 registros
#x: tabla o matriz de caracteristicas de entrada de cada registro
#
X, y = make_classification(
    n_samples=12000,#definimos cuantas filas tendremos
    n_features=6,#cada registro tendra 6 columnas o caracteristicas
    n_informative=4,#especifica que 4 de las 6 columnas qtendra info de ayuda para distinguir entre clases
    n_redundant=1,#indica que 1 columna es una combinacion lineal, es decir apunta informacion repetitiva
    n_classes=3,#habra 3 clases distintass
    weights=[0.35, 0.35, 0.30],#proporcion aproximada de registros para cada clase
    random_state=42#fija una semilla aleatoria
)

print(f"Registros: {X.shape[0]} | Columnas: {X.shape[1]} | Clases: {len(np.unique(y))}")

# 2. Dividir en entrenamiento (9,600) y prueba (2,400)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 3. Escalar características para que ninguna variable domine la distancia
escalador = StandardScaler()
X_train_esc = escalador.fit_transform(X_train)
X_test_esc = escalador.transform(X_test)

# 4. Experimentar con K, métrica y pesos (conceptos clave de la guía)
configuraciones = [
    {"k": 3, "metric": "euclidean", "weights": "uniform"},
    {"k": 5, "metric": "euclidean", "weights": "uniform"},
    {"k": 5, "metric": "euclidean", "weights": "distance"},
    {"k": 7, "metric": "manhattan", "weights": "distance"},
    {"k": 11, "metric": "euclidean", "weights": "distance"},
]

mejor_precision = -1.0
mejor_config = None
mejor_modelo = None

print("\nComparación de modelos KNN:")
for cfg in configuraciones:
    t0 = time.time()
    modelo = KNeighborsClassifier(
        n_neighbors=cfg["k"],
        metric=cfg["metric"],
        weights=cfg["weights"]
    )
    modelo.fit(X_train_esc, y_train)
    pred = modelo.predict(X_test_esc)
    duracion = time.time() - t0

    acc = accuracy_score(y_test, pred)
    print(
        f"K={cfg['k']:2d} | métrica={cfg['metric']:9s} | pesos={cfg['weights']:8s} "
        f"-> Precisión: {acc * 100:.2f}% | Tiempo: {duracion:.3f} s"
    )

    if acc > mejor_precision:
        mejor_precision = acc
        mejor_config = cfg
        mejor_modelo = modelo

# 5. Evaluación detallada del mejor modelo encontrado
y_pred_mejor = mejor_modelo.predict(X_test_esc)

print("\nMejor configuración:", mejor_config)
print(f"Precisión final en prueba: {mejor_precision * 100:.2f}%")
print("\nMatriz de confusión:")
print(confusion_matrix(y_test, y_pred_mejor))
print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred_mejor))