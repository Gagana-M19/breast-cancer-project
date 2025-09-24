import pandas as pd

# Load dataset
data = pd.read_csv("data/data.csv")

# Drop useless columns
data = data.drop(columns=["id", "Unnamed: 32"])

# Check cleaned dataset
print("Columns after cleaning:")
print(data.columns)

# Check class distribution
print("\nTarget distribution (diagnosis):")
print(data["diagnosis"].value_counts())

# Encode target variable
data["diagnosis"] = data["diagnosis"].map({"B": 0, "M": 1})

print("\nEncoded target distribution:")
print(data["diagnosis"].value_counts())

from sklearn.model_selection import train_test_split

# Features and target
X = data.drop("diagnosis", axis=1)
y = data["diagnosis"]

# Split into training (80%) and testing (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining set size:", X_train.shape)
print("Test set size:", X_test.shape)

from sklearn.preprocessing import StandardScaler

# Scale features (mean = 0, std = 1)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFirst 5 rows of scaled training data:")
print(X_train_scaled[:5])

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Train Logistic Regression
model = LogisticRegression(max_iter=500, random_state=42)
model.fit(X_train_scaled, y_train)

# Predictions
y_pred = model.predict(X_test_scaled)

# Evaluation
print("\nModel Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

"""Visualize the confusion matrix"""
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues",
            xticklabels=["Benign (0)", "Malignant (1)"],
            yticklabels=["Benign (0)", "Malignant (1)"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

import numpy as np

feature_importance = model.coef_[0]
features = X.columns

# Sort by absolute importance
sorted_idx = np.argsort(np.abs(feature_importance))[::-1]

plt.figure(figsize=(10,6))
plt.barh(range(10), feature_importance[sorted_idx[:10]], align="center")
plt.yticks(range(10), features[sorted_idx[:10]])
plt.xlabel("Coefficient Value")
plt.title("Top 10 Important Features (Logistic Regression)")
plt.gca().invert_yaxis()
plt.show()

from sklearn.ensemble import RandomForestClassifier

# -----------------------
# Train Random Forest
# -----------------------
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Predictions
rf_pred = rf_model.predict(X_test)

# Evaluation
print("\nRandom Forest Model Evaluation:")
print("Accuracy:", accuracy_score(y_test, rf_pred))
print("\nClassification Report:\n", classification_report(y_test, rf_pred))

# Confusion Matrix Heatmap
rf_cm = confusion_matrix(y_test, rf_pred)
sns.heatmap(rf_cm, annot=True, fmt="d", cmap="Greens")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Random Forest")
plt.show()

# -----------------------
# Feature Importance
# -----------------------
importances = rf_model.feature_importances_
feature_names = X.columns

# Sort features by importance
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10, 6))
sns.barplot(x=importances[indices], y=feature_names[indices])
plt.title("Feature Importance (Random Forest)")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.show()

