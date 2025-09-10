from ultralytics import YOLO
import cv2
import json
import numpy as np

# Load YOLO model
model = YOLO("yolov8n-seg.pt")  # or your fine-tuned model

# Open webcam
cap = cv2.VideoCapture(0)

# Keep track of previous positions of persons
prev_person_boxes = {}

# Capture N frames (e.g., 5) to analyze movement
frames_to_capture = 20
frame_count = 0

while frame_count < frames_to_capture:
    ret, frame = cap.read()
    if not ret:
        break
    
    results = model(frame)

    # Current frame detections
    current_persons = []

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            if label == "person":
                # Store centroid of person
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                current_persons.append((cx, cy, x1, y1, x2, y2))

    # Calculate movement and assign heuristic action
    objects_with_action = []
    for i, (cx, cy, x1, y1, x2, y2) in enumerate(current_persons):
        person_id = f"person_{i}"
        action = "walking"  # default
        
        if person_id in prev_person_boxes:
            prev_cx, prev_cy = prev_person_boxes[person_id]
            dist = np.sqrt((cx - prev_cx)**2 + (cy - prev_cy)**2)
            
            if dist < 5:
                action = "scrolling phone"
            elif dist > 20:
                action = "running"
            else:
                action = "walking"
        
        prev_person_boxes[person_id] = (cx, cy)
        objects_with_action.append({"label": "person", "action": action})
    
    # Include other objects (laptop, bottle, etc.)
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            if label != "person":
                objects_with_action.append({"label": label})
    
    frame_count += 1

cap.release()

# Prepare payload for Modal
payload = {"objects": objects_with_action}
print(json.dumps(payload, indent=2))