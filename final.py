# final.py
"""
Final unified Smart Goggles application.

Features:
- Object detection + relative distance estimation: always ON
- Navigation Mode: toggle with 'n' key OR voice "start navigation"/"stop navigation"
- Text Reading Mode: toggle with 'c' key OR voice "start reading"/"stop reading"
  * Starting one mode will automatically turn the other off
- Voice commands use Google Speech Recognition (internet required)
- TTS uses pyttsx3 (offline) via a single background speech thread + queue
"""

import cv2
import time
import threading
import queue
import os
import numpy as np
import pytesseract
from PIL import Image
from ultralytics import YOLO
import pyttsx3
import speech_recognition as sr

# ---------- Configuration ----------
MODEL_PATH = "models/yolov8n.pt"   # path to your YOLO model
CAMERA_INDEX = 0                   # 0 for default camera or replace with URL for IP camera
RESIZE_TO = (640, 480)             # inference resolution
SKIP_FRAMES = 2                    # process every 2nd frame to reduce lag
CONF_THRESH = 0.35                 # detection confidence threshold
DIST_COOLDOWN = 5.0                # seconds cooldown for repeating same distance message
NAV_COOLDOWN = 2.0                 # seconds cooldown for navigation messages
TEXT_INTERVAL = 3.0                # seconds between OCR reads when text_mode on

# Tesseract path - change if different on your system
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ---------- Load Model ----------
model = YOLO(MODEL_PATH)

# ---------- Speech (single engine in a background thread) ----------
speech_queue = queue.Queue()

def speech_worker(q: queue.Queue):
    """Background speech worker that owns the pyttsx3 engine."""
    engine = pyttsx3.init(driverName='sapi5')
    # default voice params
    while True:
        item = q.get()
        if item is None:  # shutdown signal
            q.task_done()
            break
        text, volume, rate = item
        try:
            engine.setProperty('rate', rate)
            engine.setProperty('volume', volume)
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            # on engine error, try to re-init once
            try:
                engine = pyttsx3.init(driverName='sapi5')
                engine.setProperty('rate', rate)
                engine.setProperty('volume', volume)
                engine.say(text)
                engine.runAndWait()
            except Exception:
                print("TTS failed:", e)
        q.task_done()

speech_thread = threading.Thread(target=speech_worker, args=(speech_queue,), daemon=True)
speech_thread.start()

def speak(text: str, volume: float = 1.0, rate: int = 150):
    """Enqueue a text for speech (non-blocking)."""
    if not text:
        return
    # clamp volume between 0.0 and 1.0
    volume = max(0.0, min(1.0, volume))
    speech_queue.put((text, volume, rate))

# ---------- Voice Command Listener (Google Speech Recognition) ----------
recognizer = sr.Recognizer()
mic = None
voice_commands_queue = queue.Queue()

def sr_background_listener(recognizer, audio):
    """Callback used by listen_in_background; puts recognized text into voice_commands_queue."""
    try:
        text = recognizer.recognize_google(audio)
        voice_commands_queue.put(text.lower())
    except sr.UnknownValueError:
        pass  # could not understand audio
    except Exception as e:
        print("Speech recognition error:", e)

def start_voice_listener():
    global mic
    try:
        mic = sr.Microphone()
    except Exception as e:
        print("Microphone not available:", e)
        mic = None
        return None
    # adjust for ambient noise briefly
    with mic:
        recognizer.adjust_for_ambient_noise(mic, duration=1)
    stop_listening = recognizer.listen_in_background(mic, sr_background_listener)
    return stop_listening

# ---------- Utility functions ----------
def classify_distance_by_relative_size(rel_width):
    """Return categorical distance from relative width (0..1)."""
    if rel_width > 0.45:
        return "very close"
    elif rel_width > 0.25:
        return "near"
    elif rel_width > 0.12:
        return "medium"
    else:
        return "far"

def extract_text_from_frame(frame):
    """Preprocess frame and run Tesseract OCR; returns string (may be empty)."""
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=1.5, fy=1.5)
        blur = cv2.GaussianBlur(gray, (5,5), 0)
        thresh = cv2.adaptiveThreshold(blur, 255,
                                       cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 11, 2)
        temp_file = "ocr_temp.png"
        cv2.imwrite(temp_file, thresh)
        text = pytesseract.image_to_string(Image.open(temp_file))
        os.remove(temp_file)
        return text.strip()
    except Exception as e:
        print("OCR error:", e)
        return ""

# ---------- Main control flags and cooldown trackers ----------
navigation_mode = False
text_mode = False

last_distance_spoken = {}   # key: "<label>_<dist_cat>" -> timestamp
last_nav_spoken = 0.0
last_text_time = 0.0

# ---------- Start voice listening ----------
stop_listening = start_voice_listener()
if stop_listening is None:
    print("Voice recognition not available (microphone issue). Voice commands disabled.")
else:
    print("Voice recognition active (Google) — listening for commands.")

# ---------- Video capture ----------
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print("ERROR: Cannot open camera. Exiting.")
    # stop speech thread
    speech_queue.put(None)
    speech_thread.join()
    raise SystemExit(1)

print("Smart Goggles started.")
print("Controls: 'n' toggle navigation, 'c' toggle text-read, 'q' quit.")
print("Voice commands supported: 'start navigation', 'stop navigation', 'start reading', 'stop reading'")

frame_idx = 0

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Camera frame not available, exiting.")
            break

        frame_idx += 1
        # optional frame skipping for speed
        if SKIP_FRAMES > 1 and frame_idx % SKIP_FRAMES != 0:
            # still handle queued voice commands and key presses
            # but skip heavy detection for this frame
            # check voice commands below before continue
            pass
        # Resize a copy for faster inference
        small = cv2.resize(frame, RESIZE_TO)

        # Run detection
        results = model(small)
        # annotated_frame = results[0].plot()  # for display; note: coordinates on resized image
        annotated = small.copy()

        h_s, w_s = RESIZE_TO
        center_left = w_s // 3
        center_right = 2 * w_s // 3

        # trackers for navigation decision in this frame
        obstacle_in_center = False
        left_blocked = False
        right_blocked = False

        # Parse detections safely
        if results and len(results) > 0:
            res = results[0]
            boxes = res.boxes
            if boxes is not None and len(boxes) > 0:
                # extract numpy arrays if tensors
                try:
                    xyxy = boxes.xyxy.cpu().numpy()  # shape (N,4)
                    cls_ids = boxes.cls.cpu().numpy().astype(int)
                    confs = boxes.conf.cpu().numpy()
                except Exception:
                    # fallback if attributes are already lists
                    xyxy = np.array(boxes.xyxy)
                    cls_ids = np.array(boxes.cls).astype(int)
                    confs = np.array(boxes.conf)

                for i, coords in enumerate(xyxy):
                    conf = float(confs[i])
                    if conf < CONF_THRESH:
                        continue
                    x1, y1, x2, y2 = coords.astype(int)
                    cls_id = int(cls_ids[i])
                    label = res.names[cls_id] if hasattr(res, 'names') else str(cls_id)

                    # draw box on annotated image
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(annotated, f"{label} {conf:.2f}", (x1, y1 - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,0), 1)

                    bbox_w = float(x2 - x1)
                    rel_w = bbox_w / float(w_s)
                    dist_cat = classify_distance_by_relative_size(rel_w)

                    # Distance/object announcements always ON (but with cooldown)
                    key = f"{label}_{dist_cat}"
                    now = time.time()
                    if (key not in last_distance_spoken) or (now - last_distance_spoken[key] > DIST_COOLDOWN):
                        # speak quieter by default for distance messages
                        speak(f"{label} {dist_cat}", volume=0.7, rate=150)
                        last_distance_spoken[key] = now

                    # Navigation logic if enabled
                    if navigation_mode:
                        cx = int((x1 + x2) / 2)
                        if center_left < cx < center_right:
                            obstacle_in_center = True
                        if cx < center_left:
                            left_blocked = True
                        elif cx > center_right:
                            right_blocked = True

        # If navigation mode active -> issue navigation guidance (but rate-limited)
        if navigation_mode:
            now = time.time()
            if now - last_nav_spoken > NAV_COOLDOWN:
                if obstacle_in_center:
                    # If obstacle in center, prefer telling to move left/right only if those sides are clear
                    if not left_blocked and right_blocked:
                        speak("Obstacle ahead. Move left.", volume=1.0, rate=160)
                    elif not right_blocked and left_blocked:
                        speak("Obstacle ahead. Move right.", volume=1.0, rate=160)
                    elif not left_blocked and not right_blocked:
                        # both sides free - recommend a side based on which side is more free (simple heuristic)
                        speak("Obstacle ahead. Move left or right.", volume=1.0, rate=160)
                    else:
                        speak("Obstacle ahead. Stop.", volume=1.0, rate=180)
                else:
                    speak("Path is clear. Move forward.", volume=0.8, rate=150)
                last_nav_spoken = now

        # Display status overlay (on resized annotated image)
        status_text = f"Nav: {'ON' if navigation_mode else 'OFF'} | Read: {'ON' if text_mode else 'OFF'}"
        cv2.putText(annotated, status_text, (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if (navigation_mode or text_mode) else (0,0,255), 2)

        # Show the annotated resized image
        cv2.imshow("Smart Goggles", annotated)

        # ---------- Handle keyboard and voice commands ----------
        # Keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('n'):
            navigation_mode = not navigation_mode
            if navigation_mode and text_mode:
                text_mode = False
                speak("Text reader deactivated", volume=0.8)
            speak("Navigation activated" if navigation_mode else "Navigation deactivated", volume=0.9)
            # slight pause to avoid bouncing
            time.sleep(0.2)
        elif key == ord('c'):
            text_mode = not text_mode
            if text_mode and navigation_mode:
                navigation_mode = False
                speak("Navigation deactivated", volume=0.8)
            speak("Text reader activated" if text_mode else "Text reader deactivated", volume=0.9)
            last_text_time = time.time()
            time.sleep(0.2)

        # Voice commands (from recognizer callback)
        while not voice_commands_queue.empty():
            cmd = voice_commands_queue.get()
            print("VOICE CMD:", cmd)
            # simple phrase matching
            if "start navigation" in cmd or "navigation on" in cmd or "start navigating" in cmd:
                if text_mode:
                    text_mode = False
                    speak("Text reader deactivated", volume=0.8)
                if not navigation_mode:
                    navigation_mode = True
                    speak("Navigation activated", volume=0.9)
            elif "stop navigation" in cmd or "navigation off" in cmd or "stop navigating" in cmd:
                if navigation_mode:
                    navigation_mode = False
                    speak("Navigation deactivated", volume=0.9)
            elif "start reading" in cmd or "start read" in cmd or "read now" in cmd:
                if navigation_mode:
                    navigation_mode = False
                    speak("Navigation deactivated", volume=0.8)
                if not text_mode:
                    text_mode = True
                    speak("Text reader activated", volume=0.9)
                    last_text_time = time.time()
            elif "stop reading" in cmd or "stop read" in cmd:
                if text_mode:
                    text_mode = False
                    speak("Text reader deactivated", volume=0.9)
            # else ignore unknown phrases

        # If text_mode is active: perform OCR at intervals
        if text_mode and (time.time() - last_text_time > TEXT_INTERVAL):
            last_text_time = time.time()
            # use original frame (not resized) for OCR
            text_found = extract_text_from_frame(frame)
            if text_found:
                print("OCR:", text_found)
                speak(text_found, volume=1.0, rate=140)
            else:
                speak("No readable text found", volume=0.9)

except KeyboardInterrupt:
    print("Interrupted by user.")

finally:
    # cleanup
    cap.release()
    cv2.destroyAllWindows()
    # stop voice listener background if started
    try:
        if stop_listening is not None:
            stop_listening(wait_for_stop=False)
    except Exception:
        pass
    # stop speech thread
    speech_queue.put(None)
    speech_thread.join()
    print("Exited cleanly.")
