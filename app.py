from flask import Flask, render_template, request
import pickle

# Initialize Flask app
app = Flask(__name__)

# Load trained model and vectorizer
with open("sentiment.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

@app.route("/", methods=["GET", "POST"])
def index():
    sentiment = ""
    if request.method == "POST":
        user_text = request.form["text"]

        # Convert text to vector
        text_vector = vectorizer.transform([user_text])

        # Predict sentiment
        prediction = model.predict(text_vector)[0]

        sentiment = prediction

    return render_template("index.html", sentiment=sentiment)

if __name__ == "__main__":
    app.run(debug=True)
