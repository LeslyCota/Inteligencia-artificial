import tkinter as tk#para crear ventanas, botones, etiquetas y lienzo
from tkinter import ttk#widgets tematicos
from PIL import Image, ImageDraw, ImageOps#para manejar imagenes en memoria
import numpy as np#convertir imagen de 28x28 en un arreglo numerico
import tensorflow as tf#para cargar el modelo ya entrenado y ejecutar las predicciones

#cargar el modelo guardado por entrenar.py
try:
    modelo = tf.keras.models.load_model("red_numeros.keras")#carga modelo entrenado desde el archivo guardado
except Exception as e:
    print("Error al cargar 'red_numeros.keras'. ¿Ya ejecutaste entrenar.py?")#mensaje por si no se encuentra el archivo
    raise e

class InterfazMNIST:
    def __init__(self, root):
        self.root = root
        self.root.title("Reconocimiento de Dígitos 0-9")
       
        self.color_bg = "#B883D2"#Fondo general
        self.color_panel = "#af66d9"#Marcos
        self.color_boton_pred = "#0BB481" #boton predecir
        self.color_boton_clear = "#E05A47" #boton borrar
        self.color_texto = "#FFFFFF"#texto

        self.root.configure(bg=self.color_bg)#cambiamos color de fondo
        self.root.resizable(False, False)#bloquea el cambio de tamaño de la ventana

        self.tam = 280#guarda en una variable el tamaño en pixeles del lienzo
        #posicion del mouse
        self.last_x = None#inicializamos la posicion de x
        self.last_y = None#inicializamos la posicion de y

        # Título principal
        self.lbl_titulo = tk.Label(
            root, text="DIBUJA UN NÚMERO (0-9)", 
            font=("Helvetica", 14, "bold"), bg=self.color_bg, fg="#FFFFFF"
        )
        self.lbl_titulo.pack(pady=(15, 5))

        #Panel para el lienzo
        self.frame_canvas = tk.Frame(root, bg="#D3ACEA", bd=4, relief="ridge")
        self.frame_canvas.pack(padx=20, pady=5)

        #Lienzo con fondo negro
        self.canvas = tk.Canvas(
            self.frame_canvas, width=self.tam, height=self.tam, bg="black", highlightthickness=0, cursor="pencil"
        )
        self.canvas.pack()

        #Dibujo interno escala de grises para el modelo
        self.imagen = Image.new("L", (self.tam, self.tam), color=0)
        self.dibujo = ImageDraw.Draw(self.imagen)

        #Contenedor para los botones
        self.frame_botones = tk.Frame(root, bg=self.color_bg)
        self.frame_botones.pack(pady=15, fill="x")

        #Boton predecir
        self.btn_predecir = tk.Button(
            self.frame_botones, text="Predecir", font=("Helvetica", 12, "bold"),
            bg=self.color_boton_pred, fg="#0F382E", activebackground="#0BB481",
            activeforeground="white", width=12, height=1, relief="flat", bd=0,
            command=self.predecir, cursor="hand2"
        )
        self.btn_predecir.pack(side="left", padx=(35, 10), expand=True)

        #Boton limpiar
        self.btn_limpiar = tk.Button(
            self.frame_botones, text="Limpiar", font=("Helvetica", 12, "bold"),
            bg="#553965", fg=self.color_texto, activebackground="#E05A47",
            activeforeground="white", width=12, height=1, relief="flat", bd=0,
            command=self.limpiar, cursor="hand2"
        )
        self.btn_limpiar.pack(side="right", padx=(10, 35), expand=True)

        #Panel de Resultados
        self.frame_resultado = tk.Frame(root, bg=self.color_panel, bd=1, relief="solid")
        self.frame_resultado.pack(padx=20, pady=(5, 20), fill="both", expand=True)

        self.lbl_resultado = tk.Label(
            self.frame_resultado, text="Número: -", 
            font=("Helvetica", 22, "bold"), bg=self.color_panel, fg="#00FFC4"
        )
        self.lbl_resultado.pack(pady=(10, 2))

        self.lbl_confianza = tk.Label(
            self.frame_resultado, text="Confianza: --%", 
            font=("Helvetica", 11), bg=self.color_panel, fg="#D1B8E8"
        )
        self.lbl_confianza.pack(pady=(0, 10))

        #Enlazar los eventos de arrastre del mouse
        self.canvas.bind("<ButtonPress-1>", self.iniciar_trazo)
        self.canvas.bind("<B1-Motion>", self.dibujar_trazo)

    #trae la posicion del cursor
    def iniciar_trazo(self, event):
        self.last_x = event.x#guarda la coordenada del mouse en x
        self.last_y = event.y#guarda la coordenada del mouse en y

    #metodo que se ejecuta continuamente para cuando movemos el mouse
    def dibujar_trazo(self, event):
        #revisa que tengamos un punto previo guardado
        if self.last_x is not None and self.last_y is not None:
            # Trazo grueso para que no parezca desnutrido al encoger a 28x28
            grosor = 22
            self.canvas.create_line(
                self.last_x, self.last_y, event.x, event.y,
                fill="white", width=grosor, capstyle=tk.ROUND, smooth=tk.TRUE
            )
            self.dibujo.line(
                [self.last_x, self.last_y, event.x, event.y],
                fill=255, width=grosor
            )
        self.last_x = event.x
        self.last_y = event.y

    #Metodo predecir
    def predecir(self):
        #Verificar que el lienzo no esté vacío
        bbox = self.imagen.getbbox()#si el lienzo esta vacio
        if not bbox:
            self.lbl_resultado.config(text="Dibujo vacío", fg="#FFA6A6")
            self.lbl_confianza.config(text="Escribe un número primero")
            return

        #Cortar la zona exacta donde dibujó el usuario
        recorte = self.imagen.crop(bbox)
        
        #Crear un lienzo negro de 20x20 píxeles para meter el número
        ancho, alto = recorte.size
        proporcion = 20.0 / max(ancho, alto)
        nuevo_ancho = int(ancho * proporcion)
        nuevo_alto = int(alto * proporcion)
        
        #Redimensionar el trazo proporcionalmente
        recorte_redimensionado = recorte.resize((nuevo_ancho, nuevo_alto), Image.Resampling.LANCZOS)
        
        #Crear la imagen MNIST de 28x28 y pegar el trazo justo en el centro
        img_preparada = Image.new("L", (28, 28), color=0)
        pos_x = (28 - nuevo_ancho) // 2
        pos_y = (28 - nuevo_alto) // 2
        img_preparada.paste(recorte_redimensionado, (pos_x, pos_y))
        
        #Transformar la imagen final a array numpy
        arr = np.array(img_preparada, dtype="float32") / 255.0
        
        # Expandir las dimensiones para que la red lo acepte: (1, 28, 28, 1)
        entrada = np.expand_dims(arr, axis=(0, -1))

        # Realizar la inferencia con el modelo
        probabilidades = modelo.predict(entrada, verbose=0)[0]
        numero_predicho = int(np.argmax(probabilidades))
        confianza_predicha = float(probabilidades[numero_predicho]) * 100.0

        # Mostrar resultados con colores dinámicos
        self.lbl_resultado.config(text=f"Número: {numero_predicho}", fg="#00FFC4")
        self.lbl_confianza.config(text=f"Confianza: {confianza_predicha:.1f}%")

    #definimos el metodo limpiar
    def limpiar(self):
        self.canvas.delete("all")#borramos todos los trazos debujados en el lienzo
        self.imagen = Image.new("L", (self.tam, self.tam), color=0)#crea una nueva imagen en escala de grises
        self.dibujo = ImageDraw.Draw(self.imagen)#crea un nuevo lienzo para los siguientes trazos que haremos
        self.last_x = None#reiniciamos la coordenada de x
        self.last_y = None#reiniciamos la coordenada de y
        self.lbl_resultado.config(text="Número: -", fg="#00FFC4")#regresamos la etiqueta principal del resultado a vacio
        self.lbl_confianza.config(text="Confianza: --%")#regresamos la etiqueta de confianza a cero

if __name__ == "__main__":#checamos que el archivo se este ejecutando de manera correcta
    ventana = tk.Tk()#crea la ventana principal de pa aplicacion usando tkinter
    app = InterfazMNIST(ventana)#instancia la clase de interfaz pasandole ventana para crear todos los widgets
    ventana.mainloop()#inicia el bucle principal de eventos