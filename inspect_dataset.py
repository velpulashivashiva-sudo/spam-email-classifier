import pandas as pd

file_path = "dataset/combined_data.csv/spam_dataset.csv.csv"

# Load complete dataset
df = pd.read_csv(file_path)

print("Dataset Shape:")
print(df.shape)

print("\nLabel Counts:")
print(df["label"].value_counts())

print("\nUnique Labels:")
print(df["label"].unique())

print("\nSample Email Messages:")
for label in df["label"].unique():
    print("\nLabel:", label)
    print(df[df["label"] == label]["text"].head(3))