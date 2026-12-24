import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load dataset
file_path = "dataset/combined_data.csv/spam_dataset.csv.csv"

df = pd.read_csv(file_path)

# 2. Remove missing and duplicate records
df = df.dropna(subset=["text", "label"])
df = df.drop_duplicates()

# 3. Prepare input and output
X = df["text"].astype(str)
y = df["label"].astype(int)

print("Total records:", len(df))

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# 5. Create Machine Learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_features=50000
    )),
    ("classifier", MultinomialNB())
])

# 6. Train model
print("\nTraining started...")
model.fit(X_train, y_train)

print("Training completed!")

# 7. Make predictions
y_pred = model.predict(X_test)

# 8. Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 9. Save trained model
joblib.dump(model, "model/spam_model.pkl")

print("\nModel saved successfully!")