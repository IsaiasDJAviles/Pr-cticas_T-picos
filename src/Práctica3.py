from ultralytics import YOLO

model = YOLO('yolo26n.pt')
num_imagen = 0

ROJO = "\033[92m"
RESET = "\033[0m"

for i in range(10):
    for j in range(10):
        imagen = model.predict('Image/Crowded_city.jpg', conf = i/10, iou = j/10, verbose = False)
        num_imagen += 1
        # Process results list
        for result in imagen:
            boxes = result.boxes  # Boxes object for bounding box output
            if len(boxes) > 12 and len(boxes) < 15:
                print(f"\n{ROJO} Imagen No---> {num_imagen} \n\t |Confianza: {i} |IOU: {j} |Cantidad de cajas: {len(boxes)} {RESET}")
                #result.show()  # display to screen
                # #result.save(filename="Image/result_Cc.jpg")  # save to disk