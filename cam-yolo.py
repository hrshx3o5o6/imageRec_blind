from ultralytics import YOLO
import cv2, json
import time

# Load YOLOv8 nano
model = YOLO("yolov8n-seg.pt")

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    
    results = model(frame, stream=True)  # stream=True = yields results

    detections = []
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            detections.append(label)

    # Print detections as JSON
    time.sleep(0.2)
    print(json.dumps({"objects": detections}))

    # Show annotated frame for debugging
    annotated = r.plot()
    cv2.imshow("YOLOv8 Live Detection", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()