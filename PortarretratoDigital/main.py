# Importa las clases de los otros archivos.
from analizador import AnalizadorMultimediaIA
from carrusel import CarruselMultimedia, ElementoCarrusel
from portarretrato import PortarretratoDigitalApp


# Lista de imagenes y videos que se muestran, en orden.
def obtener_elementos():
    return [
        ElementoCarrusel("imagen", "dataset/elefantes.jpg", "Elefantes"),
        ElementoCarrusel("imagen", "dataset/gatito.jpg", "Gatito"),
        ElementoCarrusel("video", "dataset/Bosque.mp4", "Bosque"),
        ElementoCarrusel("imagen", "dataset/guacamaya.avif", "Guacamaya"),
        ElementoCarrusel("imagen", "dataset/panda.webp", "Panda"),
        ElementoCarrusel("video", "dataset/Tortuga.mp4", "Tortuga"),
        ElementoCarrusel("imagen", "dataset/peces.jpg", "Peces"),
    ]


def main():
    # Crea el carrusel con los elementos.
    carrusel = CarruselMultimedia(obtener_elementos())

    # Carga los modelos de IA (descripcion, traduccion y voz).
    analizador = AnalizadorMultimediaIA()

    # Crea la aplicacion web, cambia de elemento cada 10 segundos.
    app = PortarretratoDigitalApp(
        carrusel=carrusel,
        analizador=analizador,
        intervalo_segundos=10,
    )

    # Inicia la pagina web.
    app.ejecutar()


# Ejecuta el programa solo si se corre este archivo directamente.
if __name__ == "__main__":
    main()
