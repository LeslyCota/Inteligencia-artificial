#un autoencoder es una red neuronal que aprende a comprimir datos a una representacion mas pequeña
#y luego reconstruirlos; este ejercicio estima calificaciones de peliculas a partir de los patrones de usuarios para recomendar las mejores no vistas

import numpy as np #importa y da alias de np, nos ayuda a generar los datos simulados de usuarios y peliculas
import torch #es la libreria principal de deep learning con la que entrenamos el modelo
import torch.nn as nn #importa el submodulo de redes neuronaless y le da el alias de nn
from torch.utils.data import DataLoader, TensorDataset #dataloader, es una clase que toma el dataset y lo divide automaticamente, en grupos mas pequeños llamados lotes, asi el modelo no tiene que procesar los 300 usuarios de golpe, sino que lo hace por bloques
#tensordataset, empaqueta uno o mas tensores en unmismo conjunto de datos, cada fika corresponde a un ejemplo

class AutoencoderRecomendador(nn.Module):#heredamos nn.module para el registro de parametros 
    def __init__(self, num_items=10, tamano_latente=4):#indicamos cuantas peliculas tiene la entrada y salida (items), definimos el tamaño del vector comprimido (tamaño_latente)
        super().__init__()#inicializamos la estructura interna del modulo
        #camino para comprimir el vector
        self.encoder = nn.Sequential( #guardamos en self.encoder una secuencia de capas ordenadas que se ejecutaran una tras otra
            nn.Linear(num_items, 8),#transformamos un vector de 10 entradas en uno de 8 salidas
            nn.ReLU(),#introducimos no linealidad para que el modelo pueda aprender patrones complejos y no solo combinaciones lineales
            nn.Linear(8, tamano_latente),#reducimos aun mas el vector, de 8 valores pasa a 4
            nn.ReLU(),#aplicamso una regla, si un numero es mayor a 0 se queda igual, pero, si es 0 o un numero negativo nos devuelve 0
        )
        #camino para volver al vector original
        self.decoder = nn.Sequential(#secuencia de capas que nos ayudara a expandir el vector que teniamos comprimido
            nn.Linear(tamano_latente, 8),#toma el vector de 4 dimensiones y lo expande a 8
            nn.ReLU(),
            nn.Linear(8, num_items),#pasa de 8 a un vector de 10
        )

    def forward(self, x):#definimos el paso, donde entra x que es el lote de vectoress con las calificaciones de varios usuarios
        gustos_comprimidos = self.encoder(x)#comprimimos y guardamos la representacion compacta de cada usuario
        calificaciones_estimadas = self.decoder(gustos_comprimidos)#tomamos lo guardado  y lo reconstruimos al tamaño normal
        return calificaciones_estimadas#devuelve las calificaciones estimadass 

#funcion para crear datos para entrenar y probar el recomendador de peliculas
def generar_datos_peliculas(num_peliculas=10, num_usuarios=300):#usa valores por defecto de 10 peliculas y 300 usuarios
    rng = np.random.default_rng(42)#generador de numeros aleatorios con semilla de 42
    perfiles = rng.choice([0, 1], size=(num_usuarios, 2))#genera arreglo eligiendo aleatoriamente 0 o 1 en cada posicion
    matriz_base = np.zeros((num_usuarios, num_peliculas), dtype=np.float32)#crea una matriz llena de ceros de 300 filas

    mitad = num_peliculas // 2#calcula punto medio total de peliculas
    indices_grupo_a = list(range(0, mitad))#crea una lista con los indices de la primera mitad de peliculas
    indices_grupo_b = list(range(mitad, num_peliculas))#crea una lista con la segunda mitad de peliculas

    for i in range(num_usuarios):#recorre uno por uno los 300 usuarios modificando su respectiva fila
        if perfiles[i, 0] == 1:#revisa la primera columna del perfil, checando si es 1, el usuario pertenece al primer grupo de gustos
            #asigna numeros decimales aleatorios entre 3.5 y 5.0 a las  peliculas del grupo 1 o a
            matriz_base[i, indices_grupo_a] = rng.uniform(
                3.5, 5.0, size=len(indices_grupo_a)
            )
            #asigna numeros decimales aleatorios entre 1.0 y 2.5 a las  peliculas del grupo 2 o b
            matriz_base[i, indices_grupo_b] = rng.uniform(
                1.0, 2.5, size=len(indices_grupo_b)
            )
        else:#cuando no es 1, es 0 representando un patron opuesto de preferencias
            #asigna calificaciones bajas 1.0 a 2.5 a las peliculas de indices_grupo_a
            matriz_base[i, indices_grupo_a] = rng.uniform(
                1.0, 2.5, size=len(indices_grupo_a)
            )
             #asigna calificaciones altas 3.5 a 5.0 a las peliculas de indices_grupo_b
            matriz_base[i, indices_grupo_b] = rng.uniform(
                3.5, 5.0, size=len(indices_grupo_b)
            )

    #creacion de una matriz binaria que indica que calificaciones se conservan y cuales se ocultan
    mascara_vista = (
        rng.random((num_usuarios, num_peliculas)) < 0.6# genera numeros aleatorios entre 0.0 y 1.0 y evalua cuales son menores a 0.6
    ).astype(np.float32)#convierte valores booleanos a flotantes, true pasa a 1.0 y false pasa a 0.0
    matriz_observada = matriz_base * mascara_vista#multiplica elemento a elemento, si es 1 se mantiene la calificacion real, donde es 0 el valor devuelve 0

    return matriz_observada, mascara_vista #devuelve 2 matrices, la entrada con 0.0 y la guia de cuales posiciones tienen calificacion real


def perdida_enmascarada(prediccion, objetivo, mascara):
    diferencia = (prediccion - objetivo) * mascara#calcula el error de cada posicion y lo multiplica por la mascara
    cantidad_vistas = torch.sum(mascara) + 1e-8#suma todos los 1.0 de mascara para saber cuantas calificaciones observadas existen en el lote
    return torch.sum(diferencia ** 2) / cantidad_vistas#obtenemos el error cuadratico medio, unicamente sobre las calificaciones vistas

#metodo para entrenar modelo durante 60 epocas
def entrenar_recomendador(modelo, matriz_obs, mascara, dispositivo, epocas=60):
    dataset = TensorDataset(torch.tensor(matriz_obs), torch.tensor(mascara))#empareja los arreglos fila por fila
    cargador = DataLoader(dataset, batch_size=32, shuffle=True)#crea el dataloader para entregar los datos en lotes de 32 usuarios y revolver el orden en cada epoca, evitando que el modelo memorice el orden de los datos
    optimizador = torch.optim.Adam(modelo.parameters(), lr=1e-2)#inicializa el optimizador sobre los parametros, con una taza de aprendizaje de 0.01 que controla qu etan grandes son los ajustes en cada paso

    modelo.train()#pone en practica el modelo de entrenamiento
    for epoca in range(epocas):#inicia el ciclo principal de epocas, del 0 a la 59
        perdida_total = 0.0#reinicia el acumulador del error al inicio de cada epoca para sumar la perdida de cada lote
        for lote_obs, lote_mask in cargador:#recorre por lote todos los usuarios
            lote_obs = lote_obs.to(dispositivo)
            lote_mask = lote_mask.to(dispositivo)

            #ejecuta el paso hacia adelante por el encode y el decoder para obtener las calificaciones estimadas de ese lote
            prediccion = modelo(lote_obs)
            perdida = perdida_enmascarada(prediccion, lote_obs, lote_mask)#calcula el error cuadratico medio 

            optimizador.zero_grad()#limpia o pone en cero los gradientes acumulados en el paso anteriror
            perdida.backward()#calculamos que tanto contribuyo cada peso de la red al valor de la perdida
            optimizador.step()#actualiza los pesos y sesgos del modelo usando 

            #extraemos el valor numerico y lo sumamos a la perdida
            perdida_total = perdida_total + perdida.item()

        if (epoca + 1) % 15 == 0:#comprobamos si la epoca actual es multiplo de 15 para imprimir el avance para no llenar la consola con cada epoca
            promedio = perdida_total / len(cargador)#calcula el error promedio por lote en esa epoca
            print(
                f"Epoca {epoca + 1}/{epocas} - Error en calificaciones vistas: {promedio:.4f}"#imprimimos en consola el numero de epoca  y el error
            )


def recomendar_para_usuario(
    modelo, perfil_usuario, mascara_usuario, nombres_peliculas, dispositivo, top_n=3
):
    modelo.eval()#ponemos el modelo en modo evaluacion
    with torch.no_grad():#desactivamos el calculo de gradientes, este paso es para generar predicciones
        entrada = (
            torch.tensor(perfil_usuario, dtype=torch.float32)#convertimos el vector a tensor
            .unsqueeze(0)#agregamos una dimension mas al inicio, para tener lotes de 1 solo usuario
            .to(dispositivo)#mueve el tensor a cpu o cuda para que coincida con el modelo
        )
        predicciones = modelo(entrada).squeeze(0).cpu().numpy()#ejecuta el modelo con la entrada, quita la dimension extra de tamaño 1, pasa a cpu y lo convierte a arreglo de numpy

    recomendaciones = []#crea una lista vacia para guardar las recomendaciones
    for idx, puntaje in enumerate(predicciones):#recorre cada pelicula con su indice y su puntaje estimado
        if mascara_usuario[idx] == 0:#verifica si el usuario no ha visto esa pelicula
            recomendaciones.append((nombres_peliculas[idx], float(puntaje)))#agrega una tupla con el nombre de la pelicula y el puntaje como numero flotante

    recomendaciones.sort(key=lambda item: item[1], reverse=True)#ordena las recomendaciones de mayor a menor segun el puntaje estimado
    return recomendaciones[:top_n]#devuelve solo las primeras top_n recomendaciones, por defecto son 3


def main():#funcion principal que coordina todo el flujo del programa
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"#usa gpu si esta disponible, si no usa cpu
    peliculas = [#lista de las 10 peliculas disponibles para recomendar
        "Your Name",
        "Everything Everywhere All at Once",
        "Aftersun",
        "Leviticus",
        "Sinners",
        "Love untangled",
        "Anora",
        "Close",
        "Wonder",
        "Interestelar",
    ]

    matriz_obs, mascara = generar_datos_peliculas(num_peliculas=len(peliculas))#genera las calificaciones observadas y la mascara de vistas segun la cantidad de peliculas
    modelo = AutoencoderRecomendador(#crea una instancia del autoencoder con 10 items y espacio latente de 4
        num_items=len(peliculas), tamano_latente=4
    ).to(dispositivo)#mueve el modelo al dispositivo seleccionado (cpu o cuda)

    entrenar_recomendador(modelo, matriz_obs, mascara, dispositivo, epocas=60)#entrena el modelo durante 60 epocas con los datos generados

    usuario_idx = 0#selecciona el indice del usuario que vamos a inspeccionar y recomendar
    print(f"\n--- Usuario {usuario_idx} ---")#imprime un encabezado con el numero de usuario
    for i, nombre in enumerate(peliculas):#recorre todas las peliculas para mostrar el historial del usuario
        if mascara[usuario_idx, i] == 1:#si la mascara es 1, significa que el usuario ya vio la pelicula
            print(f"Vista -> {nombre}: calificacion {matriz_obs[usuario_idx, i]:.1f}")#muestra que fue vista y su calificacion con un decimal
        else:#si la mascara no es 1 (es 0), el usuario no la ha visto
            print(f"No vista -> {nombre}")#muestra que la pelicula no ha sido vista

    top_recs = recomendar_para_usuario(#obtiene las 3 mejores recomendaciones para el usuario elegido
        modelo,
        matriz_obs[usuario_idx],
        mascara[usuario_idx],
        peliculas,
        dispositivo,
        top_n=3,
    )

    print("\nTop recomendaciones para este usuario:")#imprime el titulo de la seccion de recomendaciones
    for titulo, estimado in top_recs:#recorre el top 3 de recomendaciones
        print(f"* {titulo} (puntaje estimado: {estimado:.2f})")#imprime cada pelicula recomendada y su puntaje estimado con dos decimales


if __name__ == "__main__":#comprueba que el archivo se este ejecutando directamente y no importado desde otro lado
    main()#llama a la funcion principal para arrancar el programa