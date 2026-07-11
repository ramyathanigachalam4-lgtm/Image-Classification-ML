from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt
import numpy as np

print("Loading Dataset...")

digits = load_digits()

X = digits.data
y = digits.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Random Forest Model...")

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:\n")
print(classification_report(y_test, predictions))

# --------------------------
# Graph 1 - Sample Images
# --------------------------

plt.figure(figsize=(10,4))

for i in range(5):
    plt.subplot(1,5,i+1)
    plt.imshow(digits.images[i], cmap="gray")
    plt.title(f"Digit {digits.target[i]}")
    plt.axis("off")

plt.suptitle("Sample Images from Dataset")
plt.show()

# --------------------------
# Graph 2 - Accuracy Chart
# --------------------------

plt.figure(figsize=(6,5))

bars = plt.bar(
    ["Random Forest"],
    [accuracy]
)

plt.ylim(0,1)

plt.title("Model Accuracy")

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        height,
        f"{height:.3f}",
        ha="center"
    )

plt.show()

# --------------------------
# Graph 3 - Confusion Matrix
# --------------------------

cm = confusion_matrix(
    y_test,
    predictions
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot()

plt.title("Confusion Matrix")
plt.show()

# --------------------------
# Graph 4 - Predictions
# --------------------------

plt.figure(figsize=(10,4))

for i in range(5):

    plt.subplot(1,5,i+1)

    plt.imshow(
        X_test[i].reshape(8,8),
        cmap="gray"
    )

    plt.title(
        f"P:{predictions[i]}"
    )

    plt.axis("off")

plt.suptitle("Model Predictions")
plt.show()

print("\nProject Completed Successfully!")