from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load trained machine learning model
model = joblib.load("model/spam_model.pkl")


@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    confidence = None
    email_text = ""

    if request.method == "POST":

        email_text = request.form.get("email", "").strip()

        if email_text:

            prediction = model.predict([email_text])[0]
            probabilities = model.predict_proba([email_text])[0]

            confidence = round(max(probabilities) * 100, 2)

            if prediction == 1:
                result = "SPAM EMAIL"
            else:
                result = "LEGITIMATE EMAIL"

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        email_text=email_text
    )


if __name__ == "__main__":
    app.run(debug=True) 