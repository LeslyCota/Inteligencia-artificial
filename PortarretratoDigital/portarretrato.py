import base64
import mimetypes
import os
import urllib.parse
import gradio as gr


# Estilos de la pagina: marco cafe, centrado y barra de botones.
ESTILO_PORTARRETRATO = """
footer {
    display: none !important;
}

.contenedor-centrado {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
}

.marco-cuadrado-cafe {
    width: 460px;
    height: 280px;
    border: 10px solid #6F4E37;
    border-radius: 4px;
    padding: 10px;
    box-sizing: border-box;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    margin: 0 auto;
    background-color: #111111;
}

.marco-cuadrado-cafe img,
.marco-cuadrado-cafe video {
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
}

.barra-botones-debajo {
    width: 480px;
    max-width: 92vw;
    margin: 10px auto 0 auto;
}
"""


# Pagina web del portarretrato: muestra imagenes y videos con su descripcion y audio.
class PortarretratoDigitalApp:
    def __init__(self, carrusel, analizador, intervalo_segundos=10):
        self.carrusel = carrusel
        self.analizador = analizador
        self.intervalo_segundos = intervalo_segundos
        # Es True mientras se procesa un elemento, evita cambios al mismo tiempo.
        self.ocupado = False
        self.interfaz = self.construir_interfaz()

    # Convierte una ruta relativa en ruta completa.
    def obtener_ruta_absoluta(self, ruta):
        return os.path.abspath(ruta)

    # Crea la direccion web con la que el navegador pide un archivo (se usa en videos).
    def construir_url_archivo(self, ruta_absoluta):
        ruta_url = urllib.parse.quote(ruta_absoluta.replace("\\", "/"))
        return f"/gradio_api/file={ruta_url}"

    # Convierte un archivo en texto para incluirlo directo en el HTML (se usa en imagenes y audios).
    def archivo_a_data_uri(self, ruta_absoluta, mime_por_defecto="image/jpeg"):
        # Detecta el tipo de archivo por su extension.
        tipo_mime, _ = mimetypes.guess_type(ruta_absoluta)
        if not tipo_mime:
            tipo_mime = mime_por_defecto
        with open(ruta_absoluta, "rb") as archivo:
            datos_b64 = base64.b64encode(archivo.read()).decode("ascii")
        return f"data:{tipo_mime};base64,{datos_b64}"

    # Crea un reproductor de audio invisible con la descripcion hablada.
    def etiqueta_audio_oculta(self, ruta_audio, reproducir=True):
        if not ruta_audio or not os.path.exists(ruta_audio):
            return ""
        url_audio = self.archivo_a_data_uri(ruta_audio, "audio/wav")
        autoplay_attr = "autoplay" if reproducir else ""
        return f'<audio src="{url_audio}" {autoplay_attr} style="display:none;"></audio>'

    # Arma el HTML de una imagen dentro del marco, con su audio.
    def crear_html_imagen(self, ruta_abs, ruta_audio, reproducir_audio=True):
        src_img = self.archivo_a_data_uri(ruta_abs, "image/jpeg")
        audio_html = self.etiqueta_audio_oculta(ruta_audio, reproducir=reproducir_audio)
        return (
            f'<div class="marco-cuadrado-cafe"><img src="{src_img}" alt="Imagen" /></div>'
            f"{audio_html}"
        )

    # Arma el HTML de un video dentro del marco, con su audio.
    def crear_html_video(self, ruta_abs, ruta_audio, reproducir=True):
        url = self.construir_url_archivo(ruta_abs)
        # En bucle se reproduce solo y sin sonido, en pausa muestra los controles.
        atributos = (
            "autoplay loop muted playsinline" if reproducir else "controls muted playsinline"
        )
        audio_html = self.etiqueta_audio_oculta(ruta_audio, reproducir=reproducir)
        return (
            f'<div class="marco-cuadrado-cafe">'
            f'<video src="{url}" {atributos}></video>'
            f'</div>'
            f'{audio_html}'
        )

    # Prepara un elemento para mostrarlo: devuelve indice, HTML del marco y descripcion.
    def renderizar_elemento(self, indice, elemento, reproducir_video=True):
        self.ocupado = True
        try:
            ruta_abs = self.obtener_ruta_absoluta(elemento.ruta)

            # Si el archivo no existe, muestra un aviso.
            if not os.path.exists(ruta_abs):
                html_error = '<div class="marco-cuadrado-cafe"><p style="color:white;">Archivo no encontrado</p></div>'
                return (
                    indice,
                    html_error,
                    f"No existe: {ruta_abs}",
                )

            # Si es una imagen, la analiza con la IA y la muestra.
            if elemento.es_imagen():
                try:
                    _, descripcion, ruta_audio = self.analizador.analizar_imagen(ruta_abs)
                    html_img = self.crear_html_imagen(
                        ruta_abs, ruta_audio, reproducir_audio=True
                    )
                    return (
                        indice,
                        html_img,
                        descripcion,
                    )
                except Exception as error:
                    print("ERROR AL PROCESAR IMAGEN:", ruta_abs, "->", error)
                    return (
                        indice,
                        '<div class="marco-cuadrado-cafe"><p style="color:white;">Error al cargar imagen</p></div>',
                        f"Error en imagen: {error}",
                    )

            # Si es un video, lo analiza con la IA y lo muestra.
            if elemento.es_video():
                try:
                    _, descripcion, ruta_audio = self.analizador.analizar_video(ruta_abs)
                    html_vid = self.crear_html_video(
                        ruta_abs, ruta_audio, reproducir=reproducir_video
                    )
                    return (
                        indice,
                        html_vid,
                        descripcion,
                    )
                except Exception as error:
                    # Si falla la IA, muestra el video sin audio.
                    print("ERROR AL PROCESAR VIDEO:", ruta_abs, "->", error)
                    html_vid = self.crear_html_video(
                        ruta_abs, None, reproducir=reproducir_video
                    )
                    return (
                        indice,
                        html_vid,
                        f"Error en video: {error}",
                    )

            # Si no es imagen ni video, deja el marco vacio.
            return (
                indice,
                '<div class="marco-cuadrado-cafe"></div>',
                "",
            )
        finally:
            self.ocupado = False

    # Muestra el primer elemento al abrir la pagina.
    def cargar_inicio(self):
        indice, elemento = self.carrusel.obtener_actual()
        return self.renderizar_elemento(
            indice,
            elemento,
            reproducir_video=self.carrusel.en_bucle,
        )

    # Cambia de elemento cada cierto tiempo, gr.skip() deja todo sin cambios.
    def tick_bucle(self):
        if not self.carrusel.en_bucle or self.ocupado:
            return [gr.skip(), gr.skip(), gr.skip()]

        indice, elemento = self.carrusel.siguiente()
        return self.renderizar_elemento(indice, elemento, reproducir_video=True)

    # Boton Siguiente.
    def ir_siguiente(self):
        if self.ocupado:
            return [gr.skip(), gr.skip(), gr.skip()]
        indice, elemento = self.carrusel.siguiente()
        return self.renderizar_elemento(
            indice,
            elemento,
            reproducir_video=self.carrusel.en_bucle,
        )

    # Boton Anterior.
    def ir_anterior(self):
        if self.ocupado:
            return [gr.skip(), gr.skip(), gr.skip()]
        indice, elemento = self.carrusel.anterior()
        return self.renderizar_elemento(
            indice,
            elemento,
            reproducir_video=self.carrusel.en_bucle,
        )

    # Boton Pausar bucle / Reanudar bucle.
    def alternar_bucle(self):
        activo = self.carrusel.alternar_bucle()
        etiqueta_boton = "Pausar bucle" if activo else "Reanudar bucle"
        indice, elemento = self.carrusel.obtener_actual()

        # Si es un video, lo vuelve a dibujar con o sin controles.
        if elemento.es_video():
            ruta_abs = self.obtener_ruta_absoluta(elemento.ruta)
            _, _, ruta_audio = self.analizador.analizar_video(ruta_abs)
            html_vid = self.crear_html_video(ruta_abs, ruta_audio, reproducir=activo)
            return etiqueta_boton, html_vid

        # Si es una imagen, solo cambia el texto del boton.
        return etiqueta_boton, gr.skip()

    # Construye la pagina con sus componentes y los conecta con las funciones.
    def construir_interfaz(self):
        with gr.Blocks(title="Portarretrato Digital", css=ESTILO_PORTARRETRATO) as app:
            gr.Markdown("<h1 style='text-align: center;'>Portarretrato Digital</h1>")

            # Temporizador que activa el cambio automatico.
            temporizador = gr.Timer(self.intervalo_segundos)
            # Guarda el indice del elemento actual.
            estado_indice = gr.State(0)

            with gr.Column(elem_classes=["contenedor-centrado"]):
                # Marco donde se ve la imagen o el video.
                visor_multimedia = gr.HTML(
                    value='<div class="marco-cuadrado-cafe"></div>'
                )

                # Botones de control.
                with gr.Row(elem_classes=["barra-botones-debajo"]):
                    btn_anterior = gr.Button("Anterior")
                    btn_siguiente = gr.Button("Siguiente")
                    btn_pausa = gr.Button("Pausar bucle")

                # Cuadro donde aparece la descripcion de la IA.
                texto_salida = gr.Textbox(
                    label="Predicción",
                    value="",
                    interactive=False,
                    lines=2,
                )

            # Componentes que se actualizan, en el mismo orden que devuelve renderizar_elemento.
            salidas = [
                estado_indice,
                visor_multimedia,
                texto_salida,
            ]

            # Conecta cada evento con su funcion.
            app.load(fn=self.cargar_inicio, inputs=None, outputs=salidas)
            temporizador.tick(fn=self.tick_bucle, inputs=None, outputs=salidas)
            btn_anterior.click(fn=self.ir_anterior, inputs=None, outputs=salidas)
            btn_siguiente.click(fn=self.ir_siguiente, inputs=None, outputs=salidas)
            btn_pausa.click(
                fn=self.alternar_bucle,
                inputs=None,
                outputs=[btn_pausa, visor_multimedia],
            )

        return app

    # Inicia la pagina, permite servir archivos de dataset y de la carpeta de audios.
    def ejecutar(self):
        carpeta_dataset = os.path.abspath("dataset")
        self.interfaz.launch(
            allowed_paths=[carpeta_dataset, self.analizador.carpeta_audio]
        )
