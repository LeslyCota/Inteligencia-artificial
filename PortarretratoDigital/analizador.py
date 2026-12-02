import os
import tempfile
import uuid
import numpy as np
import soundfile as sf
import torch
from PIL import Image
# Modelos de IA: BLIP describe imagenes, M2M100 traduce y VITS genera la voz.
from transformers import (
    AutoTokenizer,
    BlipForConditionalGeneration,
    BlipProcessor,
    M2M100ForConditionalGeneration,
    M2M100Tokenizer,
    VitsModel,
)


# Describe imagenes y videos, los traduce al español y genera un audio.
class AnalizadorMultimediaIA:
    def __init__(
        self,
        modelo_texto="Salesforce/blip-image-captioning-base",
        modelo_traduccion="facebook/m2m100_418M",
        modelo_voz="facebook/mms-tts-spa",
    ):
        # Usa la tarjeta grafica si hay, si no usa el procesador.
        if torch.cuda.is_available():
            self.dispositivo = "cuda"
        else:
            self.dispositivo = "cpu"

        # Carga el modelo que describe imagenes (en ingles).
        self.procesador_blip = BlipProcessor.from_pretrained(modelo_texto)
        self.modelo_blip = BlipForConditionalGeneration.from_pretrained(modelo_texto).to(
            self.dispositivo
        )

        # Carga el modelo que traduce de ingles a español.
        self.tokenizer_trad = M2M100Tokenizer.from_pretrained(modelo_traduccion)
        self.tokenizer_trad.src_lang = "en"
        self.modelo_trad = M2M100ForConditionalGeneration.from_pretrained(
            modelo_traduccion
        ).to(self.dispositivo)

        # Carga el modelo que convierte texto en voz.
        self.tokenizer_voz = AutoTokenizer.from_pretrained(modelo_voz)
        self.modelo_voz = VitsModel.from_pretrained(modelo_voz).to(self.dispositivo)

        # Carpeta temporal donde se guardan los audios.
        self.carpeta_audio = os.path.join(tempfile.gettempdir(), "portarretrato_audios")
        os.makedirs(self.carpeta_audio, exist_ok=True)

        # Guarda los resultados para no analizar dos veces el mismo archivo.
        self.cache_resultados = {}

    # Saca un fotograma del video para poder describirlo como imagen.
    def extraer_fotograma_video(self, ruta_video):
        import av

        contenedor = av.open(ruta_video)
        stream = contenedor.streams.video[0]
        total_frames = stream.frames
        # Elige el fotograma de la mitad del video.
        objetivo = total_frames // 2 if total_frames and total_frames > 1 else 0

        imagen_pil = None
        indice_frame = 0
        # Recorre el video hasta llegar al fotograma elegido.
        for frame in contenedor.decode(video=0):
            if indice_frame >= objetivo:
                imagen_pil = frame.to_image().convert("RGB")
                break
            indice_frame = indice_frame + 1

        contenedor.close()

        if imagen_pil is None:
            raise ValueError("No se pudo extraer un fotograma del video.")

        return imagen_pil

    # Genera la descripcion en ingles de una imagen.
    def describir_imagen_pil(self, imagen):
        # Convierte la imagen a numeros que entiende el modelo.
        entradas = self.procesador_blip(images=imagen, return_tensors="pt").to(
            self.dispositivo
        )

        # Genera el texto (sin entrenar el modelo), maximo 40 tokens para que sea corto.
        with torch.no_grad():
            salida_ids = self.modelo_blip.generate(**entradas, max_new_tokens=40)

        # Convierte el resultado a texto.
        texto_en = self.procesador_blip.decode(
            salida_ids[0], skip_special_tokens=True
        ).strip()

        # Si no genero nada, usa un texto generico.
        if not texto_en:
            texto_en = "an image"

        return texto_en

    # Abre la imagen y obtiene su descripcion en ingles.
    def generar_descripcion_ingles(self, ruta_imagen):
        imagen = Image.open(ruta_imagen).convert("RGB")
        texto_en = self.describir_imagen_pil(imagen)
        return texto_en, imagen

    # Traduce la descripcion de ingles a español.
    def traducir_a_espanol(self, texto_en):
        self.tokenizer_trad.src_lang = "en"
        entradas_trad = self.tokenizer_trad(texto_en, return_tensors="pt").to(
            self.dispositivo
        )
        # Indica que el idioma de salida es español.
        id_espanol = self.tokenizer_trad.get_lang_id("es")

        with torch.no_grad():
            trad_ids = self.modelo_trad.generate(
                **entradas_trad,
                forced_bos_token_id=id_espanol,
                max_new_tokens=60,
            )

        texto_es = self.tokenizer_trad.decode(
            trad_ids[0], skip_special_tokens=True
        ).strip()

        # Corrige palabras que el traductor escribe mal.
        texto_es = texto_es.replace("parro ", "guacamaya ")
        texto_es = texto_es.replace("bico", "pico")

        # Si la traduccion quedo vacia, usa el texto en ingles.
        if not texto_es:
            texto_es = texto_en

        print("DESCRIPCION EN ESPAÑOL:", texto_es)
        return texto_es

    # Convierte el texto en español a un archivo de audio .wav.
    def generar_archivo_audio(self, texto_espanol, nombre_base):
        # Si falla, muestra el error y continua sin audio.
        try:
            entradas_voz = self.tokenizer_voz(texto_espanol, return_tensors="pt").to(
                self.dispositivo
            )

            # Genera el sonido de la voz.
            with torch.no_grad():
                salida_audio = self.modelo_voz(**entradas_voz).waveform

            frecuencia = int(self.modelo_voz.config.sampling_rate)
            forma_onda = (
                salida_audio.squeeze().detach().cpu().numpy().astype(np.float32)
            )

            if forma_onda.size == 0:
                return None

            # Guarda el audio con un nombre unico.
            nombre_unico = f"{nombre_base}_{uuid.uuid4().hex[:6]}.wav"
            ruta_wav = os.path.join(self.carpeta_audio, nombre_unico)
            sf.write(ruta_wav, forma_onda, frecuencia)
            return ruta_wav
        except Exception as error:
            print("ERROR AL GENERAR AUDIO:", error)
            return None

    # Analiza una imagen: descripcion en ingles, traduccion y audio.
    def analizar_imagen(self, ruta_imagen):
        # Si ya se analizo antes, devuelve el resultado guardado.
        if ruta_imagen in self.cache_resultados:
            return self.cache_resultados[ruta_imagen]

        texto_en, imagen_rgb = self.generar_descripcion_ingles(ruta_imagen)
        descripcion_es = self.traducir_a_espanol(texto_en)
        nombre_sin_ext = os.path.splitext(os.path.basename(ruta_imagen))[0]
        ruta_audio = self.generar_archivo_audio(descripcion_es, nombre_sin_ext)

        # Guarda el resultado para la proxima vez.
        resultado = (imagen_rgb, descripcion_es, ruta_audio)
        self.cache_resultados[ruta_imagen] = resultado
        return resultado

    # Analiza un video usando un fotograma del mismo.
    def analizar_video(self, ruta_video):
        if ruta_video in self.cache_resultados:
            return self.cache_resultados[ruta_video]

        fotograma = self.extraer_fotograma_video(ruta_video)
        texto_en = self.describir_imagen_pil(fotograma)
        descripcion_es = self.traducir_a_espanol(texto_en)
        nombre_sin_ext = os.path.splitext(os.path.basename(ruta_video))[0]
        ruta_audio = self.generar_archivo_audio(descripcion_es, nombre_sin_ext)

        resultado = (fotograma, descripcion_es, ruta_audio)
        self.cache_resultados[ruta_video] = resultado
        return resultado
