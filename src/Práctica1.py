from ultralytics import YOLO
import numpy as np
import cv2
model = YOLO('yolov8n.pt')

resultados =  model(['Image/calle.jpg', 'Image/oficina.jpg', 'Image/car.jpg'])

def plot_bboxes(resultados, r):
    img = resultados[r].orig_img # original image
    names = resultados[r].names # class names dict
    scores = resultados[r].boxes.conf.numpy() # probabilities
    classes = resultados[r].boxes.cls.numpy() # predicted classes
    boxes = resultados[r].boxes.xyxy.numpy().astype(np.int32) # bboxes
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

for r in range(len(resultados)):

    resultado = resultados[r]

    for box in resultado.boxes:
        print(f"Clase: {int(box.cls)} | Conf: {float(box.conf):.2f} | BBox: {box.xyxy.tolist()}")
    
    print("\n")
    img = plot_bboxes(resultados, r)
    cv2.imshow("imagen", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()