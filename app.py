from flask import Flask, request, render_template_string
import os
import joblib
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

MODEL_PATH = "model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"
DATA_PATH = "IMDB Dataset.csv"

# ✅ FIXED: raw CSV URL (not GitHub HTML page)
DATA_URL = "https://raw.githubusercontent.com/selva86/datasets/master/IMDB_Dataset.csv"


def download_dataset():
    print("Downloading dataset...")
    r = requests.get(DATA_URL)

    if r.status_code != 200:
        raise Exception("Failed to download dataset")

    if "text/csv" not in r.headers.get("Content-Type", ""):
        raise Exception("Downloaded file is not CSV")

    with open(DATA_PATH, "wb") as f:
        f.write(r.content)

    print("Dataset downloaded!")


def train_model():
    print("Training model...")

    df = pd.read_csv(DATA_PATH, encoding="utf-8", on_bad_lines="skip")
    df.columns = df.columns.str.strip()

    print("Columns found:", df.columns.tolist())

    if "review" not in df.columns or "sentiment" not in df.columns:
        raise Exception(f"Expected columns not found. Got: {df.columns.tolist()}")

    X = df["review"]
    y = df["sentiment"].map({"positive": 1, "negative": 0})

    vectorizer = TfidfVectorizer(max_features=5000)
    X_vec = vectorizer.fit_transform(X)

    model = LogisticRegression(max_iter=200)
    model.fit(X_vec, y)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    print("Model trained and saved!")
    return model, vectorizer


def load_or_create_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        if not os.path.exists(DATA_PATH):
            download_dataset()
        return train_model()
    else:
        print("Loading existing model...")
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        return model, vectorizer


model, vectorizer = load_or_create_model()


# ✅ Simple HTML template
HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Sentiment Analyzer</title>
</head>
<body style="font-family: Arial; max-width: 600px; margin: 50px auto;">
    <h2>🎬 Movie Review Sentiment</h2>

    <form method="POST">
        <textarea name="text" rows="6" style="width:100%;" placeholder="Enter your review...">{{ text }}</textarea>
        <br><br>
        <button type="submit">Predict</button>
    </form>

    {% if prediction %}
        <h3>Result: {{ prediction }}</h3>
    {% endif %}
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    text = ""

    if request.method == "POST":
        text = request.form.get("text")

        if text:
            vec = vectorizer.transform([text])
            pred = model.predict(vec)[0]
            prediction = "positive 😊" if pred == 1 else "negative 😞"

    return render_template_string(HTML, prediction=prediction, text=text)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)