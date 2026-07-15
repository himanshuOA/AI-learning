from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import MinMaxScaler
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

# Scaling — SVM mein bhi zaroori!
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# SVM Model
model = SVC(
    kernel='rbf',  # RBF kernel (most common)
    C=1.0,         # Regularization parameter
    gamma='scale'  # Kernel coefficient
)
model.fit(X_train_scaled, y_train)

# Predict
predictions = model.predict(X_test_scaled)
print(f"Accuracy: {accuracy_score(y_test, predictions):.2f}")

# Naya ghar
new_house = np.array([[1700, 3, 1]])
new_scaled = scaler.transform(new_house)
result = model.predict(new_scaled)
print(f"1700sqft → {'Expensive' if result[0]==1 else 'Cheap'}")

# Support vectors kitne hain?
print(f"Support Vectors: {model.n_support_}")