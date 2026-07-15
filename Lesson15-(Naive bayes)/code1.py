from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

# Data
X = np.array([
    [1500, 3, 1], [600,  1, 0],
    [2000, 4, 1], [800,  2, 0],
    [1800, 3, 1], [700,  1, 0],
    [2200, 4, 1], [900,  2, 0],
    [1600, 3, 1], [750,  1, 0],
    [1900, 4, 1], [650,  1, 0],
    [2500, 5, 1], [850,  2, 0],
    [1700, 3, 1], [720,  1, 0],
    [2100, 4, 1], [780,  2, 0],
    [1400, 3, 1], [680,  1, 0]
])
y = np.array([1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0])

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Naive Bayes — Scaling ki zaroorat NAHI!
model = GaussianNB()
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, predictions):.2f}")

# Probability bhi dekho!
proba = model.predict_proba(X_test)
print(f"\nProbabilities:")
for i in range(len(X_test)):
    print(f"Ghar {i+1}: Cheap={proba[i][0]:.2f} Expensive={proba[i][1]:.2f}")

# Naya ghar
new_house = np.array([[1700, 3, 1]])
result = model.predict(new_house)
prob   = model.predict_proba(new_house)
print(f"\n1700sqft → {'Expensive' if result[0]==1 else 'Cheap'}")
print(f"Confidence: Expensive={prob[0][1]:.0%} Cheap={prob[0][0]:.0%}")