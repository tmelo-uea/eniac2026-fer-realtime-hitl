import cv2
import time
from ultralytics import YOLO
from collections import deque, Counter
import torch


MODEL_PATH = "best.pt"   # seu modelo treinado
CONF_THRES = 0.35        # ajuste fino
IOU_THRES = 0.5
CAM_INDEX = 0            # 0 = webcam padrão

# (opcional) suavização do “label” para evitar flicker
WINDOW = 7
history = deque(maxlen=WINDOW)

model = YOLO(MODEL_PATH)

cap = cv2.VideoCapture(CAM_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

prev = time.time()
fps = 0.0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    # inferência (stream=False aqui; você já está em loop)
    device = 0 if torch.cuda.is_available() else "cpu"

    results = model.predict(source=frame, imgsz=640, conf=0.35, iou=0.5, device=device, verbose=False)[0] 

    # desenhar resultados
    annotated = frame.copy()

    # se tiver múltiplas detecções, você pode escolher a “maior face”
    best_det = None
    best_area = 0

    for box in results.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        area = (x2 - x1) * (y2 - y1)
        if area > best_area:
            best_area = area
            best_det = (x1, y1, x2, y2, cls, conf)

        # desenha todas (opcional)
        label = f"{model.names[cls]} {conf:.2f}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(annotated, label, (x1, y1-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    # suavização: pega só a classe da maior detecção e faz “voto”
    if best_det:
        _, _, _, _, cls, _ = best_det
        history.append(cls)
        stable_cls = Counter(history).most_common(1)[0][0]
        stable_name = model.names[stable_cls]
        cv2.putText(annotated, f"Stable: {stable_name}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2)

    # FPS
    now = time.time()
    fps = 0.9 * fps + 0.1 * (1.0 / (now - prev))
    prev = now
    cv2.putText(annotated, f"FPS: {fps:.1f}",
                (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2)

    cv2.imshow("REF YOLO - Real Time", annotated)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
