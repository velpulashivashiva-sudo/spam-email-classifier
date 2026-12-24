import joblib

# Load trained model
model = joblib.load("model/spam_model.pkl")

print("SPAM EMAIL DETECTOR")
print("--------------------")

while True:

    email = input("\nEnter email message (or type exit): ")

    if email.lower() == "exit":
        break

    prediction = model.predict([email])[0]
    probabilities = model.predict_proba([email])[0]

    confidence = max(probabilities) * 100

    if prediction == 1:
        print("Result: SPAM EMAIL")
    else:
        print("Result: LEGITIMATE EMAIL")

    print("Confidence:", round(confidence, 2), "%")