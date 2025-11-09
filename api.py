from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import cv2

# --- 1. CONFIGURACIÓN INICIAL ---
app = Flask(__name__)
IMG_SIZE = (224, 224) # Tamaño de entrada de tu modelo

# Cargar el modelo de TensorFlow (cárgalo al iniciar el servidor)
try:
    MODELO = tf.keras.models.load_model('model_clasificacion_prendas.h5')
    with open('class_names.txt', 'r') as f:
        CLASES = [line.strip() for line in f]
    print("Modelo de IA y clases cargados correctamente.")
except Exception as e:
    print(f"ERROR: No se pudo cargar el modelo o las clases. Asegúrate de haber entrenado el modelo. Detalle: {e}")
    MODELO = None
    CLASES = []

# --- 2. LÓGICA DE GENERACIÓN DE OUTFITS (SIMULACIÓN) ---
def generar_outfits_simulados(clasificacion_prenda):
    """Genera 3 outfits basados en la prenda clasificada (Lógica simple)."""
    outfits = []

    if 'PANTALON' in clasificacion_prenda.upper() or 'JEAN' in clasificacion_prenda.upper():
        outfits = [
            {'nombre': 'Casual de Día', 'descripcion': 'Camiseta blanca y zapatillas deportivas.', 'prendas': ['Camiseta Blanca', 'Zapatillas Blancas']},
            {'nombre': 'Noche Elegante', 'descripcion': 'Camisa negra ajustada y botas de cuero.', 'prendas': ['Camisa Negra', 'Botas de Cuero']},
            {'nombre': 'Viernes Relajado', 'descripcion': 'Sudadera con gorro y sandalias.', 'prendas': ['Sudadera Gris', 'Sandalias']},
        ]
    elif 'CAMISA' in clasificacion_prenda.upper() or 'BLUSA' in clasificacion_prenda.upper():
        outfits = [
            {'nombre': 'Formal de Oficina', 'descripcion': 'Pantalón de vestir gris y zapatos elegantes.', 'prendas': ['Pantalón Gris', 'Zapatos Formales']},
            {'nombre': 'Look de Fin de Semana', 'descripcion': 'Shorts de mezclilla y zapatillas.', 'prendas': ['Shorts de Mezclilla', 'Zapatillas']},
        ]
    else: # Default para otras prendas (ej. Vestido, Zapato)
         outfits = [{'nombre': 'Sugerencia General', 'descripcion': 'Prendas complementarias básicas.', 'prendas': ['Pendiente de Clasificación']}]
         
    return outfits

# --- 3. ENDPOINT PRINCIPAL ---
@app.route('/classify_outfit', methods=['POST'])
def classify_and_suggest():
    if MODELO is None:
        return jsonify({'error': 'Modelo de IA no cargado. Verifique logs del servidor.'}), 500

    if 'file' not in request.files:
        return jsonify({'error': 'No se encontró la imagen en el request.'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'El archivo es inválido.'}), 400

    try:
        # Leer la imagen desde el stream de bytes
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Preprocesamiento de la imagen para el modelo
        image = image.resize(IMG_SIZE)
        img_array = np.array(image) / 255.0  # Normalización
        img_array = np.expand_dims(img_array, axis=0)  # Añadir dimensión de lote

        # Predicción del modelo
        predictions = MODELO.predict(img_array)
        score = tf.nn.softmax(predictions[0])
        predicted_index = np.argmax(score)
        
        clasificacion = CLASES[predicted_index]
        confianza = float(np.max(score))

        # Generación de Outfits
        sugerencias = generar_outfits_simulados(clasificacion)
        
        return jsonify({
            'success': True,
            'clasificacion': clasificacion,
            'confianza': confianza,
            'outfits_sugeridos': sugerencias
        })

    except Exception as e:
        return jsonify({'error': f'Error interno de procesamiento: {e}'}), 500

# --- 4. EJECUCIÓN DEL SERVIDOR ---
if __name__ == '__main__':
    # Usamos 0.0.0.0 para que sea accesible desde otros dispositivos en la red (como tu móvil)
    app.run(host='0.0.0.0', port=5000)