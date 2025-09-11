import torch
from collections import deque
from cnn_lstm_model import CNN_LSTM
from ultralytics import YOLO
import cv2
import json
import requests

MODAL_LLM_ENDPOINT = "https://harshavardhandayanand--yolo-ollama-narrator-cont-narrati-6a09b5.modal.run"

# Load YOLO model
yolo_model = YOLO("yolov8n-seg.pt")  # or your fine-tuned model

# Load CNN-LSTM model for action recognition
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_cnn_lstm = CNN_LSTM(num_classes=5)
checkpoint = torch.load("trained_models/cnn_lstm_best.pth", map_location=device)
model_dict = model_cnn_lstm.state_dict()
# Filter out mismatched keys
filtered_checkpoint = {k: v for k, v in checkpoint.items() if k in model_dict and v.shape == model_dict[k].shape}
model_dict.update(filtered_checkpoint)
model_cnn_lstm.load_state_dict(model_dict, strict=False)
model_cnn_lstm = model_cnn_lstm.to(device)
model_cnn_lstm.eval()

# Buffer to collect 8 frames for action recognition
frame_buffer = deque(maxlen=8)

# Action class mapping (example)
action_map = {
    0: "walking",
    1: "running",
    2: "jumping",
    3: "jogging",
    4: "standing",
    5: "climbing"
    # Add more as needed
}

# Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Failed to open webcam")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to capture frame")
        break

    # Run YOLO detection
    results = yolo_model(frame)
    detections = []
    # For each detection, if person, crop and preprocess
    persons = []
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = yolo_model.names[cls_id]
            if label == "person":
                # Crop person
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                person_crop = frame[y1:y2, x1:x2]
                # Preprocess: resize, to tensor, normalize
                person_crop_resized = cv2.resize(person_crop, (224, 224))
                person_tensor = torch.from_numpy(person_crop_resized).permute(2, 0, 1).float() / 255.0
                # Optionally, normalize (mean/std) if model expects
                persons.append(person_tensor)
                detections.append(label)
                # Draw box for debugging
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
            else:
                detections.append(label)

    # Fusion detections list combining static objects and person actions
    fusion_detections = detections.copy()

    # If at least one person detected, add their tensor(s) to buffer
    if persons:
        # For now, only track the first person detected per frame
        frame_buffer.append(persons[0])

    # Once buffer is full, classify action
    if len(frame_buffer) == 8:
        # Stack into sequence tensor: (seq_len, C, H, W)
        seq_tensor = torch.stack(list(frame_buffer)).unsqueeze(0).to(device)  # (1, seq_len, C, H, W)
        with torch.no_grad():
            pred = model_cnn_lstm(seq_tensor)  # shape: (1, num_classes)
            action_idx = pred.argmax(dim=1).item()
            action_label = action_map.get(action_idx, "unknown")
        fusion_detections.append("person " + action_label)
        # Optionally, clear buffer if you want to detect new action in next 8 frames
        # frame_buffer.clear()

    # Send fusion detections to LLM endpoint if any detected
    if fusion_detections:
        payload = {"objects": fusion_detections}
        response = requests.post(MODAL_LLM_ENDPOINT, json=payload)
        if response.status_code == 200:
            print("✅ Narration:", response.json())
        else:
            print("❌ Error:", response.status_code, response.text)

    # Show annotated frame for debugging
    cv2.imshow("YOLO Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()