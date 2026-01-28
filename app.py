from flask import Flask, render_template, request
import os
import pickle
from werkzeug.utils import secure_filename
from ocr.ocr_utils import extract_text

app = Flask(__name__)

# Folder to store uploaded images
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load ML model and TF-IDF vectorizer
model = pickle.load(open("fake_news_model.pkl", "rb"))
vectorizer = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return "No file uploaded"

    image = request.files["image"]
    if image.filename == "":
        return "Empty filename"

    # Save the uploaded/captured image
    filename = secure_filename(image.filename)
    path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    image.save(path)

    # OCR: Extract text safely
    try:
        text = extract_text(path)
    except Exception:
        warning_msg = "⚠️ Could not read the image. Please insert a valid news image."
        return render_template(
            "index.html",
            result=warning_msg,
            image_url=os.path.join(app.config["UPLOAD_FOLDER"], filename)
        )

    # Validate extracted text
    MIN_TEXT_LENGTH = 50  # adjust threshold based on dataset
    if not text or len(text.strip()) < MIN_TEXT_LENGTH:
        warning_msg = "⚠️ This does not appear to be a news article. Please insert a valid news image."
        return render_template(
            "index.html",
            result=warning_msg,
            image_url=os.path.join(app.config["UPLOAD_FOLDER"], filename)
        )

    # Transform text using TF-IDF and predict
    text_vec = vectorizer.transform([text])
    prediction = model.predict(text_vec)[0]
    confidence = model.predict_proba(text_vec)[0]

    # Prepare results
    result = "REAL NEWS ✅" if prediction == 1 else "FAKE NEWS ❌"
    confidence_percent = {
        "fake": round(confidence[0] * 100, 2),
        "real": round(confidence[1] * 100, 2)
    }

    # Render template with result
    return render_template(
        "index.html",
        result=result,
        confidence=confidence_percent,
        image_url=os.path.join(app.config["UPLOAD_FOLDER"], filename)
    )


if __name__ == "__main__":
    app.run(debug=True)
