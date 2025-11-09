import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
import numpy as np
import os
import cv2

# --- 1. Definir Configuraciones ---
IMG_SIZE = (224, 224) 
BATCH_SIZE = 32
EPOCHS = 10 # Se recomienda empezar con 10 y ajustar si es necesario

# --- 2. Preparación y Aumento de Datos ---
train_datagen = ImageDataGenerator(
    rescale=1./255, # Normalización
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

validation_datagen = ImageDataGenerator(rescale=1./255)

# ASEGÚRATE que estas rutas sean correctas
train_dir = 'data/train'
validation_dir = 'data/validation'

# Cargar las imágenes
try:
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical'
    )

    validation_generator = validation_datagen.flow_from_directory(
        validation_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical'
    )
except Exception as e:
    print(f"\nERROR: Asegúrate que la carpeta 'data/train' y 'data/validation' existen y contienen subcarpetas de categorías. Detalles: {e}\n")
    exit()

class_names = list(train_generator.class_indices.keys())
NUM_CLASSES = len(class_names)
print(f"\nClases detectadas: {class_names}")

# --- 3. Construcción del Modelo con Transfer Learning (MobileNetV2) ---
base_model = MobileNetV2(
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    include_top=False, 
    weights='imagenet' 
)

base_model.trainable = False # Congelar las capas base

x = base_model.output
x = GlobalAveragePooling2D()(x) 
x = Dense(1024, activation='relu')(x) 
predictions = Dense(NUM_CLASSES, activation='softmax')(x) 

model = Model(inputs=base_model.input, outputs=predictions)

# Compilar el modelo
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# --- 4. Entrenamiento y Guardado del Modelo ---
print("\n--- Iniciando Entrenamiento ---")
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=validation_generator
)

# Guardar el modelo entrenado
model_save_path = 'model_clasificacion_prendas.h5'
model.save(model_save_path)
print(f"\n✅ Modelo guardado exitosamente en: {model_save_path}")

# Guardar la lista de clases
with open('class_names.txt', 'w') as f:
    for item in class_names:
        f.write("%s\n" % item)
print("✅ Nombres de clases guardados en: class_names.txt")

# --- 5. Implementación de la Función de Predicción (Para el futuro API) ---
def clasificar_prenda(image_path, model_path=model_save_path, classes_path='class_names.txt'):
    # Cargar el modelo y las clases
    loaded_model = tf.keras.models.load_model(model_path)
    with open(classes_path, 'r') as f:
        loaded_class_names = [line.strip() for line in f]

    # Cargar y preprocesar la imagen
    img = cv2.imread(image_path)
    if img is None:
        return "Error: No se pudo cargar la imagen."

    img = cv2.resize(img, IMG_SIZE)
    img_array = np.expand_dims(img, axis=0) 
    img_array = img_array / 255.0

    # Realizar la predicción
    predictions = loaded_model.predict(img_array)
    score = tf.nn.softmax(predictions[0])

    predicted_class = loaded_class_names[np.argmax(score)]
    confidence = np.max(score)

    return {
        'clasificacion': predicted_class,
        'confianza': float(confidence)
    }

print("\nLa función 'clasificar_prenda' está lista para el siguiente paso (API).")