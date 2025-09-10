from ultralytics import YOLO
import cv2
import json
import requests

# Load YOLO model
model = YOLO("yolov8n-seg.pt")  # or your fine-tuned model

# Open webcam
cap = cv2.VideoCapture(0)
ret, frame = cap.read()
cap.release()

if not ret:
    print("❌ Failed to capture frame")
    exit()

# Run detection once
results = model(frame)

# Collect objects
objects = []
for r in results:
    for box in r.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        objects.append(label)

payload = {"objects": objects}
print("📸 Detected Objects:", payload)

# Send to Modal
endpoint = "https://harshavardhandayanand--yolo-ollama-narrator-narrationapi-query.modal.run"
response = requests.post(endpoint, json=payload)

if response.status_code == 200:
    print("✅ Narration:", response.json())
else:
    print("❌ Error:", response.status_code, response.text)