try:
    from roboflow import Roboflow  # type: ignore[import-not-found]
except ImportError as exc:
    raise ImportError(
        "La librería 'roboflow' no está instalada. Ejecuta: pip install roboflow"
    ) from exc

rf = Roboflow(api_key="zBv8SuTYzTxkm4Gf0P4B")
project = rf.workspace("isaias-avirod-gmail-com").project("tank-gabzj")
version = project.version(2)
dataset = version.download("yolov11")

from ultralytics import YOLO
model = YOLO("yolo11s.pt")

data_path = "/content/Tank-2/data.yaml"
result = model.train(data = data_path, epochs = 15, imgsz = 640)

#Modelo ya entrenado
custom_model = YOLO("/content/runs/detect/train/weights/best.pt")

# Predicción con algunas imágenes
res = custom_model("/content/Tank-2/test/images")

# Ajustar el umbral de confianza (conf) al predecir usando la ruta correcta de imágenes
#res = custom_model("/content/Tank-2/test/images", conf=0.7)

# Ver el resultado de una de las detecciones filtradas
res[0].show()

import cv2
import matplotlib.pyplot as plt

# Tomamos la imagen número 5 del set de predicciones
resultado = res[5]
imagen_orig = resultado.orig_img.copy() # Imagen original en formato BGR

# Filtramos manualmente las cajas que tengan confianza mayor o igual a 0.7
for box in resultado.boxes:
    confianza = float(box.conf[0])
    if confianza >= 0.7:
        # Obtener coordenadas de la caja de detección
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        clase = int(box.cls[0])
        nombre_clase = resultado.names[clase]

        # Dibujar el rectángulo en la imagen
        cv2.rectangle(imagen_orig, (x1, y1), (x2, y2), (0, 255, 0), 3)

        # Agregar etiqueta con el nombre y confianza
        etiqueta = f"{nombre_clase} {confianza:.2f}"
        cv2.putText(imagen_orig, etiqueta, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

# Convertir de BGR a RGB para mostrar correctamente con matplotlib
imagen_rgb = cv2.cvtColor(imagen_orig, cv2.COLOR_BGR2RGB)

# Mostrar la imagen resultante
plt.figure(figsize=(10, 10))
plt.imshow(imagen_rgb)
plt.axis('off')
plt.title("Detecciones filtradas estrictamente con Confianza >= 0.7")
plt.show()