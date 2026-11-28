import numpy as np #carga la libreria NumPy con el alias de np, nos ayuda a trabajar con arreglos numericos de manera mas rapida
import tensorflow as tf #alias tf, lo usamos para el framework que usamos para entrenar y guardar redes neuronales
from tensorflow.keras import layers, models #importar las capas de red
#models es para armar el modelo y layers son las capas que aprenderan a reconocer los numeros
#con estos dos armaremos la red neuronal sin tener que programar las matematicas de cada neurona o convolucion desde cero

#Cargar y normalizar MNIST
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()#descarga y divide el dataset MNIST en cuatro partes
#x_train: para imagenes de entrenamiento, 60,000 imagenes de 28x28 pixeles
#y_train: etiquetas de entrenamiento, es decir para saber de que numero corresponde la imagen
#x_test: imagenes de prueba, 10,000 imagenes de 28x28 con ellas checamos que tan bien generaliza el modelo
#x_test: etiquetas de prueba

#para mantener estable y rapido el entrenamiento
x_train = x_train.astype("float32") / 255.0#convierte pixeles a decimales de 32 bits, luego divide entre 255 para dejar valores entre 0.0 y 1.0
x_test = x_test.astype("float32") / 255.0#hace lo mismo que la linea de arriba pero ahora para el conjunto de prueba (test)

#conv2D de la red neuronal espera ver 3 canales y como las imagenes estan en escala de grises necesitamos agg esta otra dimension
x_train_cnn = np.expand_dims(x_train, axis=-1)#toma las imagenes del entrenamiento y les añade una dimension extra al final
x_test_cnn = np.expand_dims(x_test, axis=-1)#hace exactamente lo mismo que la linea de arriba pero para el conjunto de prueba (test)

#Modelo CNN para digitos 0-9
#creacion de modelo secuencial, una red donde las capas van una detras de otra en orden
modelo = models.Sequential([
    layers.Input(shape=(28, 28, 1)),#definimos tamaño de entrada que esperamos, es decir imagenes de 28x28 en escala de grises
    layers.Conv2D(32, (3, 3), activation="relu"),#aplica 32 filtros, que recorren la imagen buscando patrones basicos
    layers.MaxPooling2D((2, 2)),#reduce el tamaño de la imagen a la mitad toamndo el valor mas alto de cada cuadrito 2x2 para hacer los calculos mas rapidos
    layers.Conv2D(64, (3, 3), activation="relu"),#aplica 64 filtros nuevos de 3x3 sobre la capa anterior
    layers.MaxPooling2D((2, 2)),#vuelve a reducir a la mitad 2x2 para comprimir aun mas la informacion y quedarnso con las caracteristicas mas importantes
    layers.Flatten(),#convierte la matriz bidimensional en una sola lista o fila larga de numeros
    layers.Dense(128, activation="relu"),#capa oculta de 128 neuronas, que combina la informacion para predecir que formas corresponden a cada numero
    layers.Dropout(0.2),#durante el entrenamiento, se apaga al azar el 20% de las neuronas para que la red no memorice los datos de entrenamiento
    layers.Dense(10, activation="softmax"),#capa de salida con 10 neuronas una por cada numero, combierte los resultados en 10 probabilidades
])

modelo.compile(#nos da las reglas de aprendizaje del modelo
    optimizer="adam",#usara adam para ajustar los pesos de lla red en cada paso
    loss="sparse_categorical_crossentropy",#checa que tan mal se equivoca la red
    metrics=["accuracy"],#pide que durante el entrenamiento y la evaluacion se calcule la precision, que porcentaje de predicciones acierta
)

#Entrenar y evaluar
modelo.fit(#inicia el entrenamiento
    #imagenes y etiquetas          recorre 5 veces el entrenamiento, 128 imagenes, aparta el 10% de los datos para ir revisando en cada epoca que tan bien rinde
    x_train_cnn, y_train, epochs=5, batch_size=128, validation_split=0.1
)
_, acc = modelo.evaluate(x_test_cnn, y_test, verbose=0)#evalua el modelo ya entrenado con el conjunto de prueba
print(f"Precision en prueba: {acc * 100:.2f}%")#muestra en consola la precision final de la prueba

#Guardar modelo
modelo.save("red_numeros.keras")#guarda la arquitectura de los pesos aprendidos y la configuracion del modelo
print("Modelo guardado como 'red_numeros.keras'")