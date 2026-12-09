from ultralytics import YOLO
import numpy as np
import cv2
import time

model = YOLO('yolov8n.pt')

cv2.VideoCapture
cap = cv2.VideoCapture('Image/trafico.mp4')

def plot_bboxes(resultados, f):
    img = resultados[f].orig_img # original image
    names = resultados[f].names # class names dict
    scores = resultados[f].boxes.conf.numpy() # probabilities
    classes = resultados[f].boxes.cls.numpy() # predicted classes
    boxes = resultados[f].boxes.xyxy.numpy().astype(np.int32) # bboxes
    for score, cls, bbox in zip(scores, classes, boxes): # loop over all bboxes
        class_label = names[int(cls)] # class name
        label = f"{class_label} : {score:0.2f}" # bbox label
        lbl_margin = 3 #label margin
        img = cv2.rectangle(img, (bbox[0], bbox[1]),
                            (bbox[2], bbox[3]),
                            color=(0, 0, 255),
                            thickness=1)
        label_size = cv2.getTextSize(label, # labelsize in pixels 
                                     fontFace=cv2.FONT_HERSHEY_SIMPLEX, 
                                     fontScale=1, thickness=1)
        lbl_w, lbl_h = label_size[0] # label w and h
        lbl_w += 2* lbl_margin # add margins on both sides
        lbl_h += 2*lbl_margin
        img = cv2.rectangle(img, (bbox[0], bbox[1]), # plot label background
                             (bbox[0]+lbl_w, bbox[1]-lbl_h),
                             color=(0, 0, 255), 
                             thickness=-1) # thickness=-1 means filled rectangle
        cv2.putText(img, label, (bbox[0]+ lbl_margin, bbox[1]-lbl_margin), # write label to the image
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=0.8, color=(255, 255, 255 ),
                    thickness=1)
    return img

while cap.isOpened():
    ret, frame = cap.read()
    f = 0

    if not ret:
        print("No se pudo abrir/Terminó")
        break

    #Calculo de tiempo

    start = time.time()
    res = model(frame)
    fps = 1.0 / (time.time() - start)
    cv2.putText(frame, f'FPS: {fps:.2f}', (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    img = plot_bboxes(res, 0)
    cv2.imshow("Video", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()