import xml.etree.ElementTree as ET
import cv2

# 1. Función corregida: PASCAL VOC a YOLO
def voc_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h):
    img_w, img_h = float(img_w), float(img_h)
    
    xc = (xmin + xmax) / (2.0 * img_w)
    yc = (ymin + ymax) / (2.0 * img_h)
    w = (xmax - xmin) / img_w
    h = (ymax - ymin) / img_h
    
    return xc, yc, w, h

# 2. Parseo de un archivo XML genérico de VOC a TXT
def parse_voc_xml(xml_file_path, output_txt_path):
    tree = ET.parse(xml_file_path) # Usamos la variable, no el texto fijo
    root = tree.getroot()
     
    # Extraer dimensiones de la imagen
    size = root.find('size')
    img_w = int(size.find('width').text)
    img_h = int(size.find('height').text)
    
    yolo_annotations = []
    
    # Iterar sobre cada objeto detectado
    for obj in root.findall('object'):
        class_id = 0 
        bndbox = obj.find('bndbox')
        xmin = float(bndbox.find('xmin').text)
        ymin = float(bndbox.find('ymin').text)
        xmax = float(bndbox.find('xmax').text)
        ymax = float(bndbox.find('ymax').text)
        
        # Conversión
        xc, yc, w, h = voc_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h)
        yolo_annotations.append(f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
        
    # Guardar en el archivo txt
    with open(output_txt_path, 'w') as f:
         f.write('\n'.join(yolo_annotations))
        
    return yolo_annotations

# 3. Función Inversa: YOLO a VOC (Validación visual)
def yolo_to_voc(xc, yc, w, h, img_w, img_h):
    xmin = int((xc - w / 2) * img_w)
    ymin = int((yc - h / 2) * img_h)
    xmax = int((xc + w / 2) * img_w)
    ymax = int((yc + h / 2) * img_h)
    
    return xmin, ymin, xmax, ymax

# 4. Función de validación corregida para LEER el txt
def validar_conversion(imagen_path, txt_path):
    img = cv2.imread(imagen_path) # Usamos la variable
    h_img, w_img, _ = img.shape
    
    # ABRIR y LEER el archivo txt que generamos antes
    with open(txt_path, 'r') as f:
        lineas = f.readlines()
        
    # Dibujar cada objeto que esté en el txt
    for linea in lineas:
        valores = linea.strip().split(' ')
        # Extraer los valores numéricos (saltamos el class_id que es la posición 0)
        xc = float(valores[1])
        yc = float(valores[2])
        w = float(valores[3])
        h = float(valores[4])
        
        xmin, ymin, xmax, ymax = yolo_to_voc(xc, yc, w, h, w_img, h_img)
        
        # Dibujar rectángulo en la imagen
        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
        
    cv2.imshow("Validacion", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows() # Buena práctica para cerrar la ventana al terminar


# Paso 1: Convertir de XML a TXT pasando tus rutas reales
parse_voc_xml('k1_tank.xml', 'output.txt')

# Paso 2: Dibujar en la imagen leyendo el TXT generado
validar_conversion('Image/k1_tank.jpg', 'output.txt')