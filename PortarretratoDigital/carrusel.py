# Representa una imagen o un video de la lista.
class ElementoCarrusel:
    def __init__(self, tipo, ruta, titulo):
        self.tipo = tipo
        self.ruta = ruta
        self.titulo = titulo

    # Indica si el elemento es una imagen.
    def es_imagen(self):
        return self.tipo == "imagen"

    # Indica si el elemento es un video.
    def es_video(self):
        return self.tipo == "video"


# Guarda la lista de elementos y la posicion actual.
class CarruselMultimedia:
    def __init__(self, elementos):
        # Evita crear un carrusel vacio.
        if not elementos:
            raise ValueError("El carrusel debe tener al menos un elemento.")
        self.elementos = elementos
        self.indice_actual = 0
        # True cambia solo cada cierto tiempo, False esta en pausa.
        self.en_bucle = True

    # Cantidad de elementos.
    def total(self):
        return len(self.elementos)

    # Devuelve la posicion y el elemento actual.
    def obtener_actual(self):
        return self.indice_actual, self.elementos[self.indice_actual]

    # Avanza al siguiente, al llegar al final regresa al inicio.
    def siguiente(self):
        self.indice_actual = (self.indice_actual + 1) % self.total()
        return self.obtener_actual()

    # Regresa al anterior, desde el primero salta al ultimo.
    def anterior(self):
        self.indice_actual = (self.indice_actual - 1) % self.total()
        return self.obtener_actual()

    # Pausa el bucle si esta activo, o lo reanuda si esta en pausa.
    def alternar_bucle(self):
        if self.en_bucle:
            self.en_bucle = False
        else:
            self.en_bucle = True
        return self.en_bucle
