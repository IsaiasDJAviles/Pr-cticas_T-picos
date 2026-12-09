from ultralytics import YOLO
import cv2 as cv

model = YOLO('yolo26n.pt')
# Definimos la variable de captura y ajustamos el tamaño de la camara
cap = cv.VideoCapture(0)
cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)

numero_cap = 0
#Se abre adecuadamente la camara?
if not cap.isOpened():
    print("Cannot open camera")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
            print("No se pudo abrir/Terminó")
            break

    result = model.predict(frame, conf = 0.5, iou = 0.8, verbose = False)
    box = result[0].plot()
    
    cv.imshow('Deteccion objetos', box)
    #Acciones por teclado
    key = cv.waitKey(1) & 0xFF
    #Capturar la imagen
    if key  == ord('s'):
        numero_cap += 1
        cv.imwrite("Image/result" + str(numero_cap) + ".jpg", box)
        print(f"Imagen {numero_cap} guardada")

    if key == ord('q'):
        break

cap.release()
cv.destroyAllWindows()