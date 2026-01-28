import pickle

# Load model and vectorizer
model = pickle.load(open("fake_news_model.pkl", "rb"))
vectorizer = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

# Test input (you can change this text)
news_text = """
Breaking News: Scientists confirm water cures all diseases instantly.
"""

# Transform text
text_vec = vectorizer.transform([news_text])

# Predict
prediction = model.predict(text_vec)[0]
confidence = model.predict_proba(text_vec)[0]

# Output
if prediction == 1:
    print("REAL NEWS ✅")
else:
    print("FAKE NEWS ❌")

print("Confidence:", confidence)
