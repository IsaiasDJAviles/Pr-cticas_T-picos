from ultralytics import YOLO
import cv2 as cv

model = YOLO('yolo26n.pt')
# Definimos la variable de captura y ajustamos el tamaño de la camara
cap = cv.VideoCapture(0)
clases = [0, 67]

#Se abre adecuadamente la camara?
if not cap.isOpened():
    print("Cannot open camera")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
            print("No se pudo abrir/Terminó")
            break

    result = model.predict(frame, conf = 0.4, iou = 0.5, verbose = False, classes = clases, max_det = 2)
    box = result[0].plot()
    class_type = result[0].boxes.cls
    posicion = result[0].boxes.xyxy.tolist()
    a = None
    b = None
    
    for i in range(len(class_type)):
        if class_type[i] == 0:
            a = posicion[i]
        elif class_type[i] == 67:
            b = posicion[i]

    if a is not None and b is not None:

        if (a[0] < b[2] 
            and a[2] > b[0]
            and a[1] < b[3] 
            and a[3] > b[1]):
            cv.rectangle(box, (5, 5), (635, 475), (0, 0, 255), 5)
            cv.putText(box, f'ALERTA: Uso de telefono detectado', (20, 30), cv.FONT_HERSHEY_PLAIN, 1, (0, 0, 255), 2)
    
    cv.imshow('Deteccion objetos', box)
    #Acciones por teclado
    key = cv.waitKey(1) & 0xFF
    #Capturar la imagen
    if key  == ord('s'):
        cv.imwrite("Image/resultado.jpg", box)
    
    if key == ord('q'):
        break

cap.release()
cv.destroyAllWindows()