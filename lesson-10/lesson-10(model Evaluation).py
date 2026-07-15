from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score,
                             confusion_matrix)
import numpy as np

# Zyada data — 20 examples
X = np.array([
    [1500, 3, 1],
    [600,  1, 0],
    [2000, 4, 1],
    [800,  2, 0],
    [1800, 3, 1],
    [700,  1, 0],
    [2200, 4, 1],
    [900,  2, 0],
    [1600, 3, 1],
    [750,  1, 0],
    [1900, 4, 1],
    [650,  1, 0],
    [2500, 5, 1],
    [850,  2, 0],
    [1700, 3, 1],
    [720,  1, 0],
    [2100, 4, 1],
    [780,  2, 0],
    [1400, 3, 1],
    [680,  1, 0]
])

y = np.array([1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0])
# 1 = Expensive, 0 = Cheap

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Train
model = DecisionTreeClassifier(max_depth=3)
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Results
print(f"Test samples:  {len(y_test)}")
print(f"Actual:        {y_test}")
print(f"Predicted:     {predictions}")
print()
print(f"Confusion Matrix:\n{confusion_matrix(y_test, predictions)}")
print()
print(f"Accuracy:  {accuracy_score(y_test, predictions):.2f}")
print(f"Precision: {precision_score(y_test, predictions, zero_division=0):.2f}")
print(f"Recall:    {recall_score(y_test, predictions, zero_division=0):.2f}")
print(f"F1 Score:  {f1_score(y_test, predictions, zero_division=0):.2f}")