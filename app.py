from flask import Flask, request
import joblib
from src.preprocess import clean_text

app = Flask(__name__)

# Load model + vectorizer
model = joblib.load("models/model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")


@app.route('/', methods=['GET', 'POST'])
def home():
    result = ""

    if request.method == 'POST':
        text = request.form['message']

        # 🚨 Lọc input rác
        if len(text.strip()) < 5 or not any(c.isalpha() for c in text):
            return """
            <h2>Spam Classifier</h2>
            <p style='color:red;'>Invalid input</p>
            <a href="/">Back</a>
            """

        # Clean text
        text_clean = clean_text(text)

        # Vectorize
        vec = vectorizer.transform([text_clean])

        # Predict
        prediction = model.predict(vec)[0]
        proba = model.predict_proba(vec)[0]

        # Format kết quả
        result = f"{prediction} (Spam: {proba[1]*100:.2f}%, Ham: {proba[0]*100:.2f}%)"

    return f"""
    <h2>Spam Classifier</h2>
    <form method="post">
        <textarea name="message" rows="4" cols="50" placeholder="Enter your message here..."></textarea><br><br>
        <button type="submit">Predict</button>
    </form>
    <h3>Result: {result}</h3>
    """


if __name__ == "__main__":
    app.run(debug=True)