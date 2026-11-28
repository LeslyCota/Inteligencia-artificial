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

#imprime: X.shape[0].-cantidad de filas, X.shape[1].-cantidad de columnas
print(f"Registros: {X.shape[0]} | Columnas: {X.shape[1]} | Clases: {len(np.unique(y))}")

#Dividir en entrenamiento (9,600) y prueba (2,400)
X_train, X_test, y_train, y_test = train_test_split(#train: para las caracteristicas y etiquetas de prueba, test:caracteristicas y etiquetas de entrenamiento
    X, y, test_size=0.20, random_state=42, stratify=y
    #test_size para reservar el 20% de los datos para prueba y el otro 80% para entrenamiento
    #random_state fija la semilla 
    #stratify mantiene la misma proporcion de clases
)

#Escalar características para que ninguna variable domine la distancia
escalador = StandardScaler()#pone todas las columnas numericas en la misma escala para poder calcular la distancia entre puntos
X_train_esc = escalador.fit_transform(X_train)#aprende la media y la desviacion de cada columna
X_test_esc = escalador.transform(X_test)#usa la media y la desviacion calculadas 

#Experimentar con K, métrica y pesos 
configuraciones = [
    {"k": 3, "metric": "euclidean", "weights": "uniform"},#k: cuantos vecinos cercanos se consultan
    {"k": 5, "metric": "euclidean", "weights": "uniform"},#metric:manera en la que se mide la distancia entre puntos, linea recta o sumando diferencias?
    {"k": 5, "metric": "euclidean", "weights": "distance"},#weights: decide que clase asignar a cada dato
    {"k": 7, "metric": "manhattan", "weights": "distance"},
    {"k": 11, "metric": "euclidean", "weights": "distance"},
]

mejor_precision = -1.0#inicio del modelo
mejor_config = None#para guardar el diccionario ganador con mejor resultado
mejor_modelo = None#guarda el objeto del modelo entrenado con mejor resultado

print("\nComparación de modelos KNN:")
for cfg in configuraciones:
    t0 = time.time()#guarda la hora exacta, en segundos antes de entrenar y predecir con la configuracion actual
    #crear el clasificador
    modelo = KNeighborsClassifier(
        n_neighbors=cfg["k"],#nuevos vecinos
        metric=cfg["metric"],#distancia
        weights=cfg["weights"]#tipo de voto
    )
    modelo.fit(X_train_esc, y_train)#registra los modelos, datos de entrenamiento y etiquetas
    pred = modelo.predict(X_test_esc)#predice las clases, comparandolas con los vecinos cercanos
    duracion = time.time() - t0#resta el tiempo inicial al timepo actual parea saber ccuanto tiempo se tardo

    #calcula la proporcion de los registros que fueron clasificados correctamente
    acc = accuracy_score(y_test, pred)
    #imprime los pesos, precision en porcentaje y el tiempo en segundos
    print(
        f"K={cfg['k']:2d} | métrica={cfg['metric']:9s} | pesos={cfg['weights']:8s} "
        f"-> Precisión: {acc * 100:.2f}% | Tiempo: {duracion:.3f} s"
    )

    #calcula cual es la mejor precision si la calculada actualmente o la ya guardada anteriormente
    if acc > mejor_precision:
        mejor_precision = acc
        mejor_config = cfg
        mejor_modelo = modelo

#Evaluación detallada del mejor modelo encontrado
y_pred_mejor = mejor_modelo.predict(X_test_esc)
#muestra que combinacion gano y su porcentaje de aciertos
print("\nMejor configuración:", mejor_config)#
print(f"Precisión final en prueba: {mejor_precision * 100:.2f}%")
#imprimimos matriz, cada fila es la clase real y cada columna es la clase predicha
#numeros en diagonal son los aciertos y los de afuera son los errores
print("\nMatriz de confusión:")
print(confusion_matrix(y_test, y_pred_mejor))
#muestra la precision, el porcentaje que logro detectar el modelo y el balance entre la precision y el que logro detectar el modelo
print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred_mejor))