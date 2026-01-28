from ocr.ocr_utils import extract_text

print("Starting OCR test...")

try:
    text = extract_text("sample.png")
    print("OCR OUTPUT:")
    print(text)
except Exception as e:
    print("ERROR:", e)

print("OCR test finished.")
