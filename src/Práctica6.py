from ultralytics import YOLO
import numpy as np
import cv2 as cv

model = YOLO('yolo26n.pt')
puntos = np.array([[[100,200], [350,150], [400,400], [80,380]]], dtype=np.int32)

cap = cv.VideoCapture(0)

if not cap.isOpened():
    print("No se puede abrir la camara")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("No se puede procesar/ Fin")
        break

    #Predicción del modelo
    result = model.predict(frame, verbose = False, classes = 0, conf = 0.5, iou = 0.4)
    annotated_frame = result[0].plot()
    #Zona resttingida
    cv.polylines(annotated_frame, puntos, True, (150, 255, 150), 10)
    cv.putText(annotated_frame, f'Zona Restingida', (100, 165), cv.FONT_HERSHEY_PLAIN, 1, (150, 255, 150), 2)
    #Punto base de apoyo (pies de la persona)
    caja_persona = result[0].boxes.xyxy.cpu().numpy()
    #Existe al menos una caja
    if len(caja_persona) > 0:
        #Desempaquetado
        xmin, ymin, xmax, ymax = caja_persona[0]
        
        Px = (xmin + xmax) / 2
        Py = ymax
        cv.circle(annotated_frame, (int(Px), int(Py)), 0, (0, 0, 255), 5)
        #Verificar si esta en la zona restringida
        inside = cv.pointPolygonTest(puntos, (Px, Py), False)
        if inside >= 0:
            cv.polylines(annotated_frame, puntos, True, (0, 0, 255), 10)
            cv.putText(annotated_frame, f'PERSONA EN LA ZONA RESTRINGIDA', (100, 140), cv.FONT_HERSHEY_PLAIN, 1, (0, 0, 255), 2)
            
    #Imagen
    cv.imshow('Caja delimitadora', annotated_frame)

    #Tecla
    key = cv.waitKey(1) & 0XFF

    if key == ord('q'):
        print("Saliendo...")
        break

cap.release()
cv.destroyAllWindows()