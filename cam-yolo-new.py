from ultralytics import YOLO
import cv2
import json
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from collections import deque
from cnn_lstm_model import CNN_LSTM

# Load YOLO model
model = YOLO("yolov8n-seg.pt")  # or your fine-tuned model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load pretrained CNN+LSTM model
model_cnn_lstm = CNN_LSTM(num_classes=12)  
model_cnn_lstm.load_state_dict(torch.load("trained_models/cnn_lstm_best.pth", map_location=device))
model_cnn_lstm.to(device)
model_cnn_lstm.eval()

# Define transforms (same as used during training)
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Open webcam
cap = cv2.VideoCapture(0)

# Maintain per-person frame buffers
person_buffers = {}

# Buffer length for CNN+LSTM
buffer_len = 8

# Maintain last predicted action per person to avoid duplicate prints
last_predicted_actions = {}

# Maintain previous centroid positions for heuristic fallback
prev_person_boxes = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    results = model(frame)

    # Current frame detected persons
    current_persons = []

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            if label == "person":
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                current_persons.append((cx, cy, x1, y1, x2, y2))

    objects_with_action = []
    prediction_changed = False

    for i, (cx, cy, x1, y1, x2, y2) in enumerate(current_persons):
        person_id = f"person_{i}"
        # Crop person from frame
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            # If crop failed due to invalid bbox, skip
            continue
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        img_tensor = transform(crop_rgb)
        
        # Initialize buffer if not present
        if person_id not in person_buffers:
            person_buffers[person_id] = deque(maxlen=buffer_len)
            last_predicted_actions[person_id] = None
            prev_person_boxes[person_id] = None
        
        person_buffers[person_id].append(img_tensor)

        # If buffer full, predict action
        if len(person_buffers[person_id]) == buffer_len:
            seq_tensor = torch.stack(list(person_buffers[person_id]), dim=0).unsqueeze(0).to(device)  # (1, seq_len, C, H, W)
            with torch.no_grad():
                output = model_cnn_lstm(seq_tensor)
                pred = torch.argmax(output, dim=1).item()
            # Map prediction to action label
            action_map = {0: "walking", 1: "running", 2: "very still", 3: "jumping", 4: "sitting"}
            action = action_map.get(pred, "unknown")
        else:
            action = "unknown"

        # Heuristic fallback if action is unknown
        if action == "unknown":
            prev_centroid = prev_person_boxes.get(person_id)
            if prev_centroid is not None:
                dist = np.linalg.norm(np.array([cx, cy]) - np.array(prev_centroid))
                # Define thresholds (pixels)
                if dist < 2:
                    action = "very still"
                elif dist < 10:
                    action = "walking"
                else:
                    action = "running"
            else:
                # No previous centroid, cannot compute movement
                action = "unknown"

        # Update previous centroid
        prev_person_boxes[person_id] = (cx, cy)

        # Check if prediction changed for this person
        if action != "unknown" and last_predicted_actions.get(person_id) != action:
            last_predicted_actions[person_id] = action
            prediction_changed = True

        objects_with_action.append({"label": "person", "action": action})

    # Include other objects (laptop, bottle, etc.)
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            if label != "person":
                objects_with_action.append({"label": label})
    
    # Print JSON only if at least one person's prediction changed and no persons have only unknown actions
    # Actually, print only when prediction_changed is True
    if prediction_changed:
        payload = {"objects": objects_with_action}
        print(json.dumps(payload, indent=2))

cap.release()