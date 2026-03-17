import cv2
import time
import threading
import pyttsx3
import pytesseract
from PIL import Image
import numpy as np
import os
from ultralytics import YOLO

# Path to Tesseract OCR (change if different)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Load YOLO model
model = YOLO("models/yolov8n.pt")

# --- Thread-safe TTS ---
def speak(text, distance_level="medium"):
    def run():
        engine = pyttsx3.init(driverName='sapi5')
        engine.setProperty('rate', 150)

        # Volume based on distance
        if distance_level == "very_close":
            engine.setProperty('volume', 1.0)
        elif distance_level == "near":
            engine.setProperty('volume', 0.8)
        elif distance_level == "medium":
            engine.setProperty('volume', 0.6)
        else:
            engine.setProperty('volume', 0.4)

        engine.say(text)
        engine.runAndWait()
        engine.stop()

    threading.Thread(target=run, daemon=True).start()

# --- Distance classification ---
def classify_distance(rel_width):
    if rel_width > 0.45:
        return "Very Close"
    elif rel_width > 0.25:
        return "Near"
    elif rel_width > 0.12:
        return "Medium"
    else:
        return "Far"

def map_distance_label(dist_cat):
    if dist_cat == "Very Close":
        return "very_close"
    elif dist_cat == "Near":
        return "near"
    elif dist_cat == "Medium":
        return "medium"
    else:
        return "far"

# --- OCR function ---
def extract_text(frame):
    filename = "capture.jpg"
    cv2.imwrite(filename, frame)

    img = cv2.imread(filename)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=1.5, fy=1.5)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )

    processed_filename = "processed.jpg"
    cv2.imwrite(processed_filename, thresh)
    text = pytesseract.image_to_string(Image.open(processed_filename))

    os.remove(filename)
    os.remove(processed_filename)
    return text.strip()

# --- Flags ---
navigation_mode = False
text_mode = False
last_text_time = 0
TEXT_INTERVAL = 3  # seconds between OCR reads

last_spoken = {}
COOLDOWN = 5  # seconds cooldown

# --- Video Capture ---
#url = "http://192.168.31.200:8080/video"
#cap = cv2.VideoCapture(url)
cap = cv2.VideoCapture(0)

print("Smart Goggles Running...")
print("Press 'n' to toggle navigation | 'c' to toggle text reader | 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    annotated_frame = results[0].plot()
    names = results[0].names
    detected_objects = set()

    h, w, _ = frame.shape
    frame_center = w // 2
    obstacle_in_center = False
    left_clear, right_clear = True, True

    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        label = names[cls_id]

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        bbox_width = x2 - x1
        rel_width = bbox_width / w
        dist_cat = classify_distance(rel_width)
        obj_center = (x1 + x2) // 2

        current_time = time.time()
        key = f"{label}_{dist_cat}"

        # --- Always On Object + Distance Estimation ---
        if key not in last_spoken or current_time - last_spoken[key] > COOLDOWN:
            speak(f"{label} {dist_cat}", volume=0.9)
            last_spoken[key] = current_time

        # For navigation if active
        if navigation_mode:
            if w // 3 < obj_center < 2 * w // 3:
                obstacle_in_center = True
            if obj_center < w // 3:
                left_clear = False
            elif obj_center > 2 * w // 3:
                right_clear = False

        detected_objects.add(label)

    # --- Navigation Mode ---
    if navigation_mode:
        if obstacle_in_center:
            if left_clear:
                level = map_distance_label(dist_cat)
                speak("Obstacle ahead. Move left", level)
            elif right_clear:
                speak("Obstacle ahead. Move right.", volume=1.0)
            else:
                speak("Obstacle ahead. Stop.", volume=1.0)
        else:
            speak("Path is clear. Move forward.", volume=0.9)

    # --- Text Reading Mode ---
    if text_mode and time.time() - last_text_time > TEXT_INTERVAL:
        last_text_time = time.time()
        text_found = extract_text(frame)
        if text_found:
            print("Text Detected:\n", text_found)
            speak(text_found)
        else:
            speak("No readable text found")

    # --- Display Frame ---
    cv2.putText(
        annotated_frame,
        f"Navigation: {'ON' if navigation_mode else 'OFF'} | Text Reader: {'ON' if text_mode else 'OFF'}",
        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if navigation_mode or text_mode else (0, 0, 255), 2
    )
    cv2.imshow("Smart Goggles", annotated_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('n'):
        navigation_mode = not navigation_mode
        speak("Navigation activated" if navigation_mode else "Navigation deactivated")
        time.sleep(0.3)
    elif key == ord('c'):
        text_mode = not text_mode
        speak("Text reader activated" if text_mode else "Text reader deactivated")
        time.sleep(0.3)
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()