import pandas as pd

df = pd.read_csv("heart_disease_uci.csv")

# Create binary target
df["target"] = df["num"].apply(lambda x: 0 if x == 0 else 1)

print(df["target"].value_counts())

# Drop old column
df = df.drop("num", axis=1)

# Separate features and label
x = df.drop("target", axis=1)
y = df["target"]

print("Features shape:", x.shape)
print("Label shape:", y.shape)

# Encode categorical columns
x = pd.get_dummies(x, drop_first=True)

print("Features after encoding:", x.shape)

# 🔹 FIX: Handle missing values
x = x.fillna(x.mean())

from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

print("Training set", x_train.shape)
print("Testing set", x_test.shape)

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

model = LogisticRegression(max_iter=1000)

# Train model
model.fit(x_train, y_train)

# Predict
y_pred = model.predict(x_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)