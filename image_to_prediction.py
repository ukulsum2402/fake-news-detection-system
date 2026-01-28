import pickle
from ocr.ocr_utils import extract_text

# Load model and vectorizer
model = pickle.load(open("fake_news_model.pkl", "rb"))
vectorizer = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

print("Starting image-based fake news detection...")

# Image path
image_path = "sample.png"   # same image you tested OCR with

# OCR
text = extract_text(image_path)

print("\n--- OCR EXTRACTED TEXT ---\n")
print(text)

# Vectorize text
text_vec = vectorizer.transform([text])

# Predict
prediction = model.predict(text_vec)[0]
confidence = model.predict_proba(text_vec)[0]

print("\n--- PREDICTION ---\n")

if prediction == 1:
    print("REAL NEWS ✅")
else:
    print("FAKE NEWS ❌")

print("Confidence:", confidence)
