import cv2
import pytesseract

# Set the path to tesseract executable (adjust if needed)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def preprocess_image(image_path):
    img = cv2.imread(image_path)

    if img is None:
        return None

    # Resize for consistent OCR (important for real-world images)
    img = cv2.resize(img, (1000, 1400))

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Improve contrast using OTSU thresholding
    gray = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )[1]

    # Overwrite image with processed version
    cv2.imwrite(image_path, gray)

    return image_path


def extract_text(image_path):
    processed_path = preprocess_image(image_path)

    if processed_path is None:
        return ""

    img = cv2.imread(processed_path)
    if img is None:
        return ""

    text = pytesseract.image_to_string(img, lang="eng")
    return text
