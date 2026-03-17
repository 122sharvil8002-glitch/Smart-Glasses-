import cv2
import pytesseract
from difflib import SequenceMatcher

# Update path if needed
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# --- SAME OCR FUNCTION (copy from main code) ---
def extract_text(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=1.5, fy=1.5)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    thresh = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )

    text = pytesseract.image_to_string(thresh)
    return text.strip()

# --- Accuracy function ---
def calculate_accuracy(predicted, actual):
    return SequenceMatcher(None, predicted, actual).ratio()

# --- Load ground truth ---
def load_ground_truth(file):
    gt = {}
    with open(file, 'r') as f:
        for line in f:
            name, text = line.strip().split("=")
            gt[name] = text
    return gt

gt = load_ground_truth("ground_truth.txt")

total_score = 0

for img_name, actual_text in gt.items():
    img = cv2.imread(f"dataset/{img_name}")
    predicted = extract_text(img)

    acc = calculate_accuracy(predicted, actual_text)
    total_score += acc

    print(f"\n{img_name}")
    print("Predicted:", predicted)
    print("Actual:", actual_text)
    print("Accuracy:", round(acc, 2))

print("\nAverage Accuracy:", round(total_score / len(gt), 2))
